import streamlit as st
import numpy as np
import torch

st.set_page_config(page_title="9 · Mamba-2 / SSD", layout="wide", page_icon="⚡")

from core.pretrained import load_t5, load_mamba1
from core.scratch_ssd import (
    init_ssd_params, build_semiseparable_matrix, build_1ss_mask,
    ssd_quadratic, softmax_causal_attention,
)
from utils.tokenizer_utils import encode_text
from utils.sample_inputs import SAMPLE_TEXTS
from viz.ssd_viz import (
    plot_decay_distribution, plot_semiseparable_matrix,
    plot_1ss_mask_comparison, plot_ssd_vs_attention_equivalence,
    plot_mask_comparison, plot_block_decomposition,
    plot_arithmetic_intensity,
)

# ── Header ────────────────────────────────────────────────────────────────────
st.title("9 · Mamba-2 / SSD  —  From Recurrence to Matrix Multiply")
st.markdown("""
> **Why Mamba-2?**
> Mamba-1 solved content-based selection, but its hardware-aware scan has low
> arithmetic intensity (~2.5 ops/byte) — far below the threshold where GPU tensor
> cores engage. Mamba-2 re-derives the recurrence as a **matrix multiply**:
> restrict A to scalar-times-identity and the full SSM transformation becomes a
> semiseparable matrix `M = L ∘ (C·Bᵀ)`. This looks exactly like masked kernel
> attention, enabling chunked matmul-based training that is 2–8× faster.
""")
st.caption("← [Page 8](08_mamba_ssm) introduced S4/S6 discretization and the selection mechanism")
st.divider()

# ── Sidebar controls  (shared key names for cross-page consistency) ───────────
st.sidebar.header("SSD settings")
N = st.sidebar.slider("State size  N  (feature dim)", 2, 8, 4, key="ssm_N",
                      help="Dimension of B and C projections (SSM key/query dim)")
seed = st.sidebar.selectbox("Parameter seed", [42, 7, 99, 2024], key="ssm_seed")

st.sidebar.markdown("---")
st.sidebar.markdown("""
**SSD notation**
- **a_t** — scalar decay (A_t = a_t · I)
- **B_t** — key projection (T × N)
- **C_t** — query projection (T × N)
- **X** — value sequence (T × P)
- **L** — 1-semiseparable decay mask
- **M** = L ∘ (C · Bᵀ)  — semiseparable matrix
""")

# ── Input ─────────────────────────────────────────────────────────────────────
sample_key = st.selectbox(
    "Sample text", ["— custom —"] + list(SAMPLE_TEXTS.keys()), key="ssm_sample_09"
)
default_txt = SAMPLE_TEXTS.get(sample_key, "The cat sat on the mat")
text = st.text_input("Input text", value=default_txt, key="ssm_text")

if not text.strip():
    st.info("Enter text above.")
    st.stop()

# ── Tokenise & embeddings ─────────────────────────────────────────────────────
tokenizer, t5model = load_t5()
enc = encode_text(text, tokenizer)
tokens = enc["display_tokens"]
L = len(tokens)

token_ids_t = torch.tensor(enc["display_ids"])
with torch.no_grad():
    embeddings = t5model.shared(token_ids_t).detach()   # (L, 512)

# Normalised embedding norms as scalar input signal (same convention as page 08)
raw_norms = torch.norm(embeddings, dim=-1)
x_signal = (raw_norms - raw_norms.mean()) / (raw_norms.std() + 1e-6)

# ── Demo sequence (T=8, independent of user text) ─────────────────────────────
T_DEMO = 8
demo_tokens = [f"t{i}" for i in range(T_DEMO)]
with torch.no_grad():
    demo_params = init_ssd_params(T_DEMO, N=N, P=1, seed=seed)
    a_demo  = demo_params["a_seq"]     # (T_DEMO,)
    B_demo  = demo_params["B_seq"]     # (T_DEMO, N)
    C_demo  = demo_params["C_seq"]     # (T_DEMO, N)
    X_demo  = demo_params["X"]         # (T_DEMO, 1)

    ssd_result  = ssd_quadratic(X_demo, a_demo, B_demo, C_demo)
    attn_out, attn_weights = softmax_causal_attention(C_demo, B_demo, X_demo)
    causal_mask = torch.tril(torch.ones(T_DEMO, T_DEMO))


# ══════════════════════════════════════════════════════════════════════════════
# § ① Pretrained Δ distribution — what trained models actually learn
# ══════════════════════════════════════════════════════════════════════════════
st.subheader("① Learned Δ and A Distribution — What Training Discovers")

st.markdown("""
Before deriving the math, look at what a real trained Mamba model learns.
After training on language, different state channels develop **different memory horizons**:
some learn to integrate slowly (A_bar ≈ 1, long memory) and others locally
(A_bar ≈ 0, recent context only). This is the SSM analogue of attention head diversity —
and it emerges purely from the SSD training objective, not from any explicit design choice.
""")

mamba1_weights = load_mamba1()
source_note = (
    f"Source: **{mamba1_weights['model_id']}** (block 0)"
    if mamba1_weights["source"] == "pretrained"
    else f"⚠️ Pretrained model unavailable — showing **random weights** of the same shape. "
         f"({mamba1_weights['model_id']})"
)
st.caption(source_note)

st.plotly_chart(
    plot_decay_distribution(
        mamba1_weights["A_bar_vals"],
        mamba1_weights["dt_bias"],
        source_label=mamba1_weights["model_id"],
    ),
    use_container_width=True,
)
st.caption(
    "Left: channels with Ā near 1 maintain long-range context; near 0 = local attention only. "
    "Right: Δ bias distribution — small bias → small Δ → slow decay. "
    "The diversity of memory horizons is a feature, not a bug."
)

with st.expander("🔍 How does A_bar relate to memory horizon?"):
    st.latex(r"\bar{A} = \exp(\Delta \cdot A), \quad A < 0 \Rightarrow \bar{A} \in (0, 1)")
    st.markdown(r"""
The effective *memory horizon* (how many past steps still have ≥ 50% influence) is:

$$\tau_{1/2} = \frac{\ln 2}{-\ln \bar{A}} \approx \frac{0.693}{1 - \bar{A}} \quad (\bar{A} \approx 1)$$

A channel with Ā = 0.99 has τ ≈ 69 steps. A channel with Ā = 0.5 has τ = 1 step.
Trained models spread this spectrum — they discover that language needs both
long-distance and short-distance pattern matching simultaneously.
""")


# ══════════════════════════════════════════════════════════════════════════════
# § ② The semiseparable matrix M
# ══════════════════════════════════════════════════════════════════════════════
st.divider()
st.subheader("② The Semiseparable Matrix  M = L ∘ (C · Bᵀ)")

col_left, col_eq = st.columns([3, 2])
with col_left:
    st.markdown("""
When A_t = a_t · **I** (scalar times identity), the entire SSM can be written as a
single matrix-vector product  **Y = M · X**  where:

- **L** is the 1-semiseparable decay mask:  L[t, s] = ∏_{k=s+1}^{t} a_k
- **G = C·Bᵀ** is the gram matrix of inner products between query (C) and key (B) vectors
- **M = L ∘ G** is their element-wise (Hadamard) product

Every sub-block of M on or below the diagonal has rank ≤ N.
This is the defining property of N-semiseparable matrices.
""")
with col_eq:
    st.latex(r"""
M_{t,s} = \underbrace{\prod_{k=s+1}^{t} a_k}_{L_{t,s}} \cdot
\underbrace{C_t^\top B_s}_{G_{t,s}} \quad (t \ge s)
""")

with torch.no_grad():
    M_demo, L_demo, G_demo = build_semiseparable_matrix(a_demo, B_demo, C_demo)

st.plotly_chart(plot_semiseparable_matrix(M_demo, demo_tokens), use_container_width=True)
st.caption(f"Demo sequence: T={T_DEMO}, N={N}. Lower-triangular — future tokens cannot influence past.")

st.markdown("#### 1-SS mask L alongside M")
st.plotly_chart(plot_1ss_mask_comparison(M_demo, L_demo, demo_tokens), use_container_width=True)
st.caption(
    "Left: the L mask encodes cumulative decay (brighter = slower decay, remembered longer). "
    "Right: M = L ∘ G weights each token pair by both proximity-decay and content-similarity."
)


# ══════════════════════════════════════════════════════════════════════════════
# § ③ SSD  =  Masked Kernel Attention
# ══════════════════════════════════════════════════════════════════════════════
st.divider()
st.subheader("③ SSD = Masked Kernel Attention  —  The Core Duality")

st.markdown("""
**For viewers without the transformer background (self-contained intro):**

Standard attention computes `Y = softmax(QKᵀ / √d) · V`: each output position is a
weighted sum of value vectors, where weights come from how similar the query is to each key.
A **causal** mask forces the softmax to zero out future tokens. **Masked kernel attention**
replaces softmax with any lower-triangular mask — here, the data-dependent decay mask L.
""")

col_math, col_eq2 = st.columns([2, 1])
with col_math:
    st.markdown("""
SSD computes the same output two ways:
1. **Via M matrix:** `Y = M · X`  where M = L ∘ (C·Bᵀ)
2. **Via attention form:** `Y = (L ∘ QKᵀ) · V`  with Q=C, K=B, V=X

Both produce **identical outputs** — this is not an approximation, it is an algebraic identity.
""")
with col_eq2:
    st.latex(r"Y = (L \circ CB^\top)\cdot X")
    st.latex(r"\equiv M \cdot X")

st.markdown("#### Numerical equivalence verification")
st.plotly_chart(
    plot_ssd_vs_attention_equivalence(
        ssd_result["Y_M"], ssd_result["Y_attn"], demo_tokens
    ),
    use_container_width=True,
)

st.divider()
st.markdown("#### Three views of token mixing")
st.markdown("""
Placing the three masks side-by-side shows where SSMs sit in the landscape of sequence models:
- **Causal mask**: binary (0/1) — which positions are allowed to mix at all
- **Softmax attention**: normalised rows, data-dependent — fully learned content routing
- **SSD L mask**: data-dependent exponential decay — NOT normalised (no competition between tokens)

The SSD mask is the only one where **past tokens can still have large weight** even far back
(if the model learned slow decay), independent of the current query content.
""")
st.plotly_chart(
    plot_mask_comparison(
        causal_mask, attn_weights, L_demo, demo_tokens
    ),
    use_container_width=True,
)
st.caption(
    "Key difference from softmax: SSD rows do not sum to 1 — each position independently "
    "decides how much to retain from history via the decay Ā, not how to distribute a fixed budget."
)


# ══════════════════════════════════════════════════════════════════════════════
# § ④ Block decomposition — why it's GPU-efficient
# ══════════════════════════════════════════════════════════════════════════════
st.divider()
st.subheader("④ Block Decomposition  —  Diagonal Matmuls + Cheap Cross-Chunk Scan")

st.markdown("""
The semiseparable structure enables a divide-and-conquer algorithm:

- **Diagonal blocks** (same chunk, t and s in same window): computed via the §③ quadratic form
  as a dense matmul — GPU tensor cores can run at full throughput.
- **Off-diagonal blocks** (cross-chunk): have rank ≤ N. They are mediated through a *small set of
  chunk-boundary states* (only C = T/Q vectors) updated by a short scalar SSM scan.

The bottleneck scan runs over **chunk count C** not **sequence length T**.
For T=2048 with block size Q=64: C=32 steps, vs. 2048 for a naïve scan.
""")

block_size = st.select_slider(
    "Block size  Q", options=[2, 4, 8], value=4, key="ssd_block_size",
    help="Intra-chunk window size — must divide T=8 for this demo"
)

st.plotly_chart(plot_block_decomposition(M_demo, block_size, demo_tokens), use_container_width=True)

n_chunks = T_DEMO // block_size
flops_scan    = T_DEMO * N * N
flops_quad    = T_DEMO ** 2 * N
flops_chunked = T_DEMO * N * block_size + n_chunks ** 2 * N
col_a, col_b, col_c = st.columns(3)
col_a.metric("Sequential scan FLOPs", f"{flops_scan:,}")
col_b.metric("Quadratic attention FLOPs", f"{flops_quad:,}")
col_c.metric(f"Chunked SSD FLOPs  (Q={block_size})", f"{flops_chunked:,}")

st.caption(
    f"At Q={block_size} and T={T_DEMO}: {n_chunks} chunks. "
    "Cross-chunk scan has only C² terms. "
    "Diagonal blocks are dense matmuls — tensor-core eligible."
)


# ══════════════════════════════════════════════════════════════════════════════
# § ⑤ Arithmetic intensity — where the speedup comes from
# ══════════════════════════════════════════════════════════════════════════════
st.divider()
st.subheader("⑤ Arithmetic Intensity  —  The GPU Efficiency Story")

st.markdown("""
Modern GPU tensor cores achieve peak throughput only when arithmetic intensity
(operations per byte of memory moved) exceeds ~50 ops/byte. Below this threshold,
the computation is **memory-bound** — the GPU is waiting for data, not computing.

| Mode | ops/byte | Status |
|------|---------|--------|
| Mamba-1 sequential scan | ~2.5 | ❌ Memory-bound |
| SSD chunked matmul | ~22 | ⚡ Approaching compute-bound |
| FlashAttention-2 | ~40 | ✅ Near tensor core threshold |
""")

st.plotly_chart(plot_arithmetic_intensity(), use_container_width=True)
st.caption(
    "SSD achieves 2–8× wall-clock speedup over Mamba-1 by making the dominant computation "
    "a batched matmul. FlashAttention-2 is still faster for short sequences (T < 2K) — "
    "the crossover is around 2K tokens where SSD's O(T) scaling advantage dominates."
)

with st.expander("🔍 Formula reference"):
    st.markdown("### 1-Semiseparable mask")
    st.latex(r"L[t, s] = \prod_{k=s+1}^{t} a_k \quad (t \ge s), \qquad L[t,t] = 1")
    st.markdown("### Semiseparable matrix")
    st.latex(r"M = L \circ (CB^\top), \qquad M_{t,s} = L_{t,s} \cdot (C_t^\top B_s)")
    st.markdown("### SSD quadratic form (masked attention)")
    st.latex(r"Y = (L \circ CB^\top) \cdot X \equiv M \cdot X")
    st.markdown("### Block decomposition (SSD algorithm)")
    st.latex(r"""
Y^{(\mathrm{diag})} = \bigl(L^{(j,j)} \circ C^{(j)}B^{(j)\top}\bigr)\, X^{(j)}
\quad \text{(intra-chunk, quadratic)}
""")
    st.latex(r"""
Y^{(\mathrm{off})} = \sum_{i < j} C^{(j)}\; h^{(j \leftarrow i)} \; X
\quad \text{(inter-chunk, linear scan over C chunks)}
""")

st.divider()
st.info(
    "**One limitation remains:** restricting A to scalar-times-identity forces all "
    "eigenvalues onto the positive real line [0, 1]. The hidden state can only "
    "**decay monotonically** — it cannot oscillate or flip sign. This breaks any task "
    "requiring sign-alternating patterns (parity, bracket matching, modular arithmetic)."
)
st.page_link(
    "pages/10_mamba3.py",
    label="→ Page 10: Mamba-3  —  Complex eigenvalues fix state tracking",
    icon="🌀",
)

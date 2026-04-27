import streamlit as st
import numpy as np
import torch

st.set_page_config(page_title="8 · Mamba SSM", layout="wide", page_icon="🌀")

from core.pretrained import load_t5
from core.scratch_ssm import (
    discretize, ssm_recurrence, ssm_convolution,
    selective_ssm, gated_rnn_sequence, init_ssm_params,
)
from utils.tokenizer_utils import encode_text
from utils.sample_inputs import SAMPLE_TEXTS
from viz.ssm_viz import (
    plot_discretization, plot_ssm_recurrence, plot_ssm_kernel,
    plot_recurrence_vs_convolution, plot_selective_params,
    plot_s4_vs_s6_comparison, plot_selective_copying_demo,
    plot_gating_connection, plot_mamba_block_diagram, plot_delta_effect,
)

# ── Header ────────────────────────────────────────────────────────────────────
st.title("8 · Mamba  —  Selective State Space Models")
st.markdown("""
> **Core question:** Can a recurrent model match Transformer quality while scaling
> *linearly* in sequence length?  Mamba answers yes — by making its SSM parameters
> *depend on the input*, allowing it to selectively remember signal and ignore noise.
""")
st.divider()

# ── Sidebar: SSM hyperparameters ──────────────────────────────────────────────
st.sidebar.header("SSM settings")
N = st.sidebar.slider("State size  N", min_value=1, max_value=16, value=4,
                       help="Dimension of the hidden state vector h (per channel)")
delta_fixed = st.sidebar.slider("Step size  Δ  (LTI demo)", min_value=0.1, max_value=3.0,
                                  value=0.5, step=0.1,
                                  help="Discretization step — controls memory horizon in S4")
seed = st.sidebar.selectbox("Parameter seed", [42, 7, 99, 2024], index=0)

st.sidebar.markdown("---")
st.sidebar.markdown("""
**Notation**
- **A** — state transition matrix (diagonal)
- **B** — input projection
- **C** — output projection  
- **Δ** — step size / discretization
- **Ā, B̄** — discretized (ZOH) versions
""")

# ── Input ─────────────────────────────────────────────────────────────────────
sample_key = st.selectbox(
    "Sample text", ["— custom —"] + list(SAMPLE_TEXTS.keys()), key="ssm_sample"
)
default_txt = SAMPLE_TEXTS.get(sample_key, "The cat sat on the mat")
text = st.text_input("Input text", value=default_txt, key="ssm_text")

if not text.strip():
    st.info("Enter text above.")
    st.stop()

# ── Tokenise & get embeddings ─────────────────────────────────────────────────
tokenizer, model = load_t5()
enc = encode_text(text, tokenizer)
tokens = enc["display_tokens"]
L = len(tokens)

token_ids_t = torch.tensor(enc["display_ids"])
with torch.no_grad():
    embeddings = model.shared(token_ids_t).detach()   # [L, 512]

# ── Build scalar input signal from embedding norms ────────────────────────────
# Each token's magnitude reflects its "information content" in the embedding space.
raw_norms = torch.norm(embeddings, dim=-1)             # (L,)
# Normalize to [-1, 1] so sign encodes relative strength
x_signal = (raw_norms - raw_norms.mean()) / (raw_norms.std() + 1e-6)

# ── Initialize SSM parameters (fixed, reproducible) ──────────────────────────
with torch.no_grad():
    params = init_ssm_params(N, seed=seed)
    A  = params["A"]    # (N,)  negative
    B  = params["B"]    # (N,)
    C  = params["C"]    # (N,)
    W_B = params["W_B"] # (N,)
    W_C = params["W_C"] # (N,)

    # Discretize for LTI S4
    delta_t = torch.tensor(delta_fixed)
    A_bar, B_bar = discretize(delta_t, A, B)

    # Run S4: recurrence and convolution
    s4_rec  = ssm_recurrence(A_bar, B_bar, C, x_signal)
    s4_conv = ssm_convolution(A_bar, B_bar, C, x_signal)

    # Run S6: selective SSM
    s6_out = selective_ssm(x_signal, A, W_B, W_C,
                           W_delta=1.5, delta_bias=float(delta_fixed) * 0.4)

    # Gated RNN (Theorem 1 special case)
    gate_out = gated_rnn_sequence(x_signal, linear_weight=2.0)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1: LTI SSM (S4)
# ══════════════════════════════════════════════════════════════════════════════
st.subheader("① LTI SSM — Algorithm 1 (S4)")

col_math, col_eq = st.columns([3, 2])
with col_math:
    st.markdown("""
A structured state space model maps an input sequence **x** to **y** through
a latent state **h**. With **diagonal A** (the most common form), all operations
are elementwise — fast to compute and easy to visualise.
""")
with col_eq:
    st.latex(r"""
\begin{aligned}
h_t &= \bar{A}\, h_{t-1} + \bar{B}\, x_t \\
y_t &= C\, h_t
\end{aligned}
""")

st.markdown("#### Discretization: continuous → discrete parameters")
st.latex(r"""
\bar{A} = \exp\!\left(\Delta A\right), \qquad
\bar{B} = \left(\Delta A\right)^{-1}\!\left(\exp(\Delta A) - I\right) \cdot \Delta B
""")
st.caption(
    f"Current parameters: N={N}, Δ={delta_fixed:.1f}  ·  "
    f"Ā ∈ [{A_bar.min().item():.3f}, {A_bar.max().item():.3f}]  ·  "
    f"B̄ ∈ [{B_bar.min().item():.3f}, {B_bar.max().item():.3f}]"
)

delta_sweep = torch.linspace(0.05, 4.0, 80)
st.plotly_chart(plot_discretization(delta_sweep, A, B), use_container_width=True)
st.caption(
    "Ā close to 1 (small Δ): the state decays slowly → long memory.  "
    "Ā close to 0 (large Δ): fast decay → short memory.  "
    "The negative A values ensure stability (all Ā < 1)."
)

with st.expander("🔍 Delta and memory horizon"):
    delta_range = torch.linspace(0.1, 3.5, 30)
    st.plotly_chart(plot_delta_effect(A, delta_range), use_container_width=True)
    st.markdown("""
Δ acts like the **time constant** of a leaky integrator.  Larger Δ → the model
"sees" a smaller effective context window.  In S6, Δ becomes *input-dependent*,
so the model can adapt its memory horizon per token.
""")

st.divider()
st.markdown("#### Recurrence: stepping through the sequence")
st.plotly_chart(plot_ssm_recurrence(
    s4_rec["hidden_states"], s4_rec["outputs"], s4_rec["inputs"], tokens
), use_container_width=True)
st.caption(
    "Middle panel: the hidden state h_t — every row evolves from the previous via Ā (memory) "
    "plus the new input via B̄.  Wide columns indicate slow decay; narrow = fast forgetting."
)

st.divider()
st.markdown("#### Convolution: the parallel-training form")
st.markdown(
    "For a **time-invariant** SSM, the recurrence is exactly equivalent to a "
    "global causal convolution with kernel $K[k] = C\\,\\bar{A}^k\\,\\bar{B}$."
)
st.latex(r"y = x * K, \quad K = \bigl(C\bar{B},\; C\bar{A}\bar{B},\; \ldots,\; C\bar{A}^k\bar{B},\; \ldots\bigr)")

col_k, col_eq2 = st.columns([2, 1])
with col_k:
    st.plotly_chart(plot_ssm_kernel(s4_conv["kernel"]), use_container_width=True)
with col_eq2:
    st.plotly_chart(
        plot_recurrence_vs_convolution(s4_rec["outputs"], s4_conv["outputs"], tokens),
        use_container_width=True,
    )

st.caption(
    "Left: convolution kernel — decays geometrically at rate Ā.  "
    "Right: recurrence and convolution outputs are numerically identical (max error ≈ float precision)."
)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2: Selection Mechanism (S6)
# ══════════════════════════════════════════════════════════════════════════════
st.subheader("② Selection Mechanism — Algorithm 2 (S6)")

col_lti, col_sel = st.columns(2)
with col_lti:
    st.markdown("""
**S4 (LTI) — time-invariant**
- A, B, C, Δ are **fixed** for all tokens
- Same kernel convolved with every position
- Cannot distinguish relevant tokens from noise
- ✅ Fast: computable as global convolution
- ❌ Weak at content-based selection
""")
with col_sel:
    st.markdown("""
**S6 (Selective) — time-varying**
- B, C, Δ are **functions of the current input** $x_t$
- SSM becomes time-varying → only recurrence (scan) possible
- Can *selectively* remember or forget each token
- ✅ Strong at content-based reasoning
- ⚡ Hardware-aware scan makes it efficient
""")

st.latex(r"""
B_t = s_B(x_t) = W_B\, x_t, \quad
C_t = s_C(x_t) = W_C\, x_t, \quad
\Delta_t = \text{softplus}\!\left(W_\Delta\, x_t + b\right)
""")

st.markdown("#### Input-dependent parameters (per token)")
st.plotly_chart(plot_selective_params(
    s6_out["B_seq"], s6_out["C_seq"], s6_out["delta_seq"], tokens
), use_container_width=True)
st.caption(
    "Unlike S4, **B, C, Δ all change per token**.  "
    "Tokens with near-zero embedding norm produce near-zero B — they barely update the hidden state.  "
    "Δ controls how fast the state decays at that position."
)

st.divider()
st.markdown("#### S4 vs S6 hidden-state comparison")
st.plotly_chart(plot_s4_vs_s6_comparison(
    s4_rec["hidden_states"], s6_out["hidden_states"], tokens
), use_container_width=True)
st.caption(
    "S4 (left): columns are nearly uniform — the same transition Ā applied at every step.  "
    "S6 (right): columns vary per token — the model selectively integrates information."
)

with st.expander("🔍 Why LTI models struggle with content-based reasoning"):
    st.markdown("""
In a **time-invariant** model the recurrence dynamics $\\bar{A}, \\bar{B}$ are
*constant* — identical for every token, regardless of what the token is.  The model
can only track *time* (position), not *content*.  This is why LTI SSMs like S4,
while excellent on audio (uniformly sampled, smooth), struggle on language.

The **Selective Copying** task makes this concrete:

```
Input:  A . . B . . C .   ← dots are noise tokens
Output: A   B   C         ← model must copy only coloured tokens
```

S4 is confused by the variable spacing — its fixed convolution kernel cannot
distinguish noise from signal based on *content*.  S6 solves it because
$B_t ≈ 0$ when $x_t ≈ 0$ (noise), so noise tokens literally do not update the state.
""")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3: Selective Copying Demo
# ══════════════════════════════════════════════════════════════════════════════
st.subheader("③ Selective Copying — The Motivating Task")

st.markdown("""
In the **Selective Copying** task, a few "signal" tokens are scattered among
many "noise" tokens.  The model must copy *only* the signal tokens to the output.
LTI models fail because they cannot vary how much each position influences the state;
selective SSMs succeed because $B_t \\approx 0$ for noise tokens.
""")

# Hardcoded demo sequence
DEMO_TOKENS  = ["A", "·", "·", "B", "·", "·", "C", "·"]
DEMO_VALS    = torch.tensor([1.0, 0.02, 0.01, 0.9, 0.03, 0.01, 0.95, 0.01])
DEMO_MASK    = [True, False, False, True, False, False, True, False]

with torch.no_grad():
    demo_params = init_ssm_params(N=4, seed=seed)
    d_A_bar, d_B_bar = discretize(torch.tensor(0.6), demo_params["A"], demo_params["B"])

    demo_s4 = ssm_recurrence(d_A_bar, d_B_bar, demo_params["C"], DEMO_VALS)
    demo_s6 = selective_ssm(DEMO_VALS, demo_params["A"],
                             demo_params["W_B"], demo_params["W_C"],
                             W_delta=2.0, delta_bias=0.1)

st.plotly_chart(plot_selective_copying_demo(
    DEMO_VALS, demo_s4["outputs"], demo_s6["outputs"], DEMO_MASK, DEMO_TOKENS
), use_container_width=True)
st.caption(
    "Green bars = signal tokens (A, B, C).  Grey dots = noise (·).  "
    "S4 output (grey line) responds to every token.  "
    "S6 output (green line) tracks only the signal tokens — B̄_t ≈ 0 for noise."
)

with st.expander("🔍 Why S6 succeeds: B_t for noise tokens"):
    demo_B = demo_s6["B_seq"].detach().numpy()    # (8, 4)
    import plotly.graph_objects as go
    fig_b = go.Figure()
    for i in range(demo_B.shape[1]):
        fig_b.add_trace(go.Bar(
            name=f"dim {i}", x=DEMO_TOKENS, y=demo_B[:, i]
        ))
    fig_b.update_layout(
        barmode="group", height=260,
        title="B_t values — near zero for noise tokens (·)",
        yaxis_title="B_t", xaxis_title="Token",
        template="plotly_white",
    )
    st.plotly_chart(fig_b, use_container_width=True)
    st.markdown(
        "B_t = W_B · x_t.  For noise tokens (x_t ≈ 0), all B_t values collapse to zero, "
        "so the hidden state update $\\bar{B}_t \\cdot x_t$ is also zero — the noise token "
        "is completely ignored."
    )


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4: Connection to RNN Gating (Theorem 1)
# ══════════════════════════════════════════════════════════════════════════════
st.subheader("④ Theorem 1 — Selective SSM = Gated RNN")

st.markdown("""
When we set $N=1$, $A=-1$, $B=1$, $s_\\Delta = \\text{Linear}(x)$, and
$\\tau_\\Delta = \\text{softplus}$, the selective SSM recurrence *exactly* reduces
to the classical gated RNN update:
""")

st.latex(r"""
g_t = \sigma\!\bigl(\text{Linear}(x_t)\bigr), \qquad
h_t = (1 - g_t)\, h_{t-1} + g_t\, x_t
""")

col_insight, col_gate = st.columns([2, 3])
with col_insight:
    st.markdown("""
**What the gate does**

- $g_t \\to 1$: state **updates strongly** — new information replaces old
- $g_t \\to 0$: state **persists** — old information is retained (token ignored)

This is exactly the *selection* mechanism: high-magnitude $x_t$ (signal) drives
$g_t$ toward 1; near-zero $x_t$ (noise) drives $g_t$ toward 0.

The general Δ parameter in SSMs is a **continuous generalization** of this gate,
controlling how aggressively the model updates (large Δ) vs. retains (small Δ).
""")
with col_gate:
    st.plotly_chart(plot_gating_connection(
        gate_out["gates"], gate_out["hiddens"], gate_out["inputs"], tokens
    ), use_container_width=True)

st.caption(
    "Gate (red dashed) approaches 1 for high-amplitude tokens → strong state update.  "
    "Hidden state (blue) tracks the running 'weighted memory' of the input."
)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5: Mamba Block Architecture
# ══════════════════════════════════════════════════════════════════════════════
st.subheader("⑤ The Mamba Block — Full Architecture")

col_diag, col_desc = st.columns([2, 3])
with col_diag:
    st.plotly_chart(plot_mamba_block_diagram(), use_container_width=True)

with col_desc:
    st.markdown("""
The **Mamba block** combines the H3 SSM architecture with a standard MLP gate
into a single, homogeneous block (Figure 2 in the paper):

1. **Linear (expand)** — projects input from $D$ to $2ED$  
   ($E=2$ expansion factor, so main branch gets $ED$ and gate branch gets $ED$)

2. **Main branch**: Conv1d → SSM (S6)  
   The local convolution smooths the input before the selective SSM

3. **Gate branch**: SiLU activation  
   Provides multiplicative gating (a simpler form, not interacting over sequence length)

4. **⊗ Multiply** — elementwise product of the two branches

5. **Linear (project)** — maps back from $ED$ to $D$

6. **Residual +** — adds the skip connection

**Parameter count per block:**
""")
    D = 512   # example D
    E = 2
    st.latex(rf"""3ED^2 \;\approx\; 3 \times {E} \times {D}^2 = {3*E*D*D:,}\;\text{{params for }}\;D={D}""")
    st.markdown("""
Two Mamba blocks are stacked to match the parameter count of one Transformer
MHA+MLP pair ($12D^2$), since $2 \\times 3ED^2 = 12D^2$ when $E=2$.
""")

with st.expander("🔍 Why no attention or MLP blocks?"):
    st.markdown("""
Traditional SSM architectures interleaved SSM layers with MLP blocks (e.g. H3).
Mamba *merges* them: the SSM branch handles sequence mixing (like attention) while
the gating branch provides the non-linear transformation (like the MLP FFN).

A single homogeneous stack of identical Mamba blocks is therefore simpler to tune
and faster to run than alternating SSM+MLP designs.

The result: **5× higher inference throughput** than a Transformer of similar size,
because there is no KV cache — autoregressive generation only needs the current
hidden state $h_t$ (fixed-size, independent of sequence length).
""")


# ══════════════════════════════════════════════════════════════════════════════
# Formula Reference
# ══════════════════════════════════════════════════════════════════════════════
st.divider()
with st.expander("📐 Complete Formula Reference"):
    st.markdown("### Continuous-time SSM")
    st.latex(r"""
h'(t) = A\,h(t) + B\,x(t), \qquad y(t) = C\,h(t)
""")

    st.markdown("### Discretization (ZOH)")
    st.latex(r"""
\bar{A} = \exp(\Delta A), \qquad
\bar{B} = (\Delta A)^{-1}(\exp(\Delta A) - I)\cdot\Delta B
""")

    st.markdown("### Discrete recurrence (S4)")
    st.latex(r"""
h_t = \bar{A}\,h_{t-1} + \bar{B}\,x_t, \qquad y_t = C\,h_t
""")

    st.markdown("### Convolution kernel (LTI)")
    st.latex(r"""
K = (C\bar{B},\; C\bar{A}\bar{B},\; \ldots,\; C\bar{A}^k\bar{B},\; \ldots),
\qquad y = x * K
""")

    st.markdown("### Selective parameters (S6)")
    st.latex(r"""
B_t = s_B(x_t) = \text{Linear}_N(x_t), \quad
C_t = s_C(x_t) = \text{Linear}_N(x_t), \quad
\Delta_t = \tau_\Delta(\text{Parameter} + s_\Delta(x_t))
""")

    st.markdown("### Theorem 1 — Gated RNN reduction")
    st.latex(r"""
\text{When}\ N{=}1,\ A{=}{-}1,\ B{=}1,\ s_\Delta = \text{Linear}(x),\
\tau_\Delta = \text{softplus}\,: \qquad
g_t = \sigma(\text{Linear}(x_t)),\ \
h_t = (1-g_t)\,h_{t-1} + g_t\,x_t
""")

    st.markdown("### Mamba block parameter count")
    st.latex(r"""
\underbrace{3ED^2}_{\text{linear projections}} + \underbrace{O(EDN)}_{\text{SSM terms (small)}}
\approx 12D^2 \text{ for } E{=}2
""")

st.divider()
st.info(
    "**Two problems remain at scale:**\n\n"
    "- The hardware-aware scan has ~2.5 ops/byte — far below the GPU tensor core threshold. "
    "Training Mamba-1 at scale is bottlenecked by memory bandwidth, not compute.\n\n"
    "- Restricting A to real-valued scalars forces all eigenvalues onto the positive real line. "
    "The hidden state can only decay — it cannot oscillate or flip sign. "
    "This causes Mamba-1 to fail parity, bracket counting, and any sign-alternating task."
)
st.page_link(
    "pages/09_mamba2_ssd.py",
    label="→ Page 9: Mamba-2 / SSD  —  semiseparable matrix and GPU-efficient matmul training",
    icon="⚡",
)

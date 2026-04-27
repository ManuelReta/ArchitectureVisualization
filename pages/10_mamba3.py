import math
import streamlit as st
import numpy as np
import torch

st.set_page_config(page_title="10 · Mamba-3", layout="wide", page_icon="🌀")

from core.pretrained import load_t5
from core.scratch_mamba3 import (
    parity_sequence, mamba2_real_recurrence, mamba3_complex_recurrence,
    trapezoidal_recurrence, siso_state_sequence, mimo_state_sequence,
)
from utils.tokenizer_utils import encode_text
from utils.sample_inputs import SAMPLE_TEXTS
from viz.mamba3_viz import (
    plot_eigenvalue_locus, plot_parity_comparison,
    plot_unit_disk_trajectory, plot_cumulative_phase,
    plot_lambda_vs_discretization_error,
    plot_mimo_vs_siso_state, plot_pareto_frontier,
)

# ── Header ────────────────────────────────────────────────────────────────────
st.title("10 · Mamba-3  —  Complex Eigenvalues, Trapezoidal Discretization, and MIMO")
st.markdown("""
> **Why Mamba-3?**
> Mamba-2 (SSD) introduced hardware-efficient training, but restricting A to
> real-valued scalars leaves all state-transition eigenvalues on the positive
> real segment [0, 1]. This prevents the hidden state from **oscillating** —
> a property required for parity, bracket counting, and any sign-alternating task.
> Mamba-3 removes this restriction with three orthogonal additions:
>
> 1. **Complex eigenvalues** via data-dependent RoPE — enables oscillatory state dynamics
> 2. **Trapezoidal discretization** — blend of current and previous inputs, removes external conv
> 3. **MIMO rank-R state updates** — replaces memory-bound outer products with tensor-core matmuls
""")
st.caption("← [Page 9](09_mamba2_ssd) showed the SSD duality and WHY the scan bottleneck matters")
st.divider()

# ── Sidebar controls (shared key names) ───────────────────────────────────────
st.sidebar.header("Mamba-3 settings")
N = st.sidebar.slider("State size  N  (even)", 2, 8, 4, step=2, key="ssm_N",
                      help="Must be even — pairs of dims form 2×2 rotation blocks")
seed = st.sidebar.selectbox("Parameter seed", [42, 7, 99, 2024], key="ssm_seed")

st.sidebar.markdown("---")
st.sidebar.markdown("""
**Mamba-3 extras**
- **θ_t** — data-dependent rotation frequency
- **φ_t** — cumulative phase (RoPE-like)
- **λ_t** — trapezoidal blend gate
- **R** — MIMO rank
- **H** ∈ R^{N×P} — state matrix
""")

# ── Input ─────────────────────────────────────────────────────────────────────
sample_key = st.selectbox(
    "Sample text", ["— custom —"] + list(SAMPLE_TEXTS.keys()), key="ssm_sample_10"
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

token_ids_t = torch.tensor(enc["display_ids"])
with torch.no_grad():
    embeddings = t5model.shared(token_ids_t).detach()

raw_norms = torch.norm(embeddings, dim=-1)
x_signal = (raw_norms - raw_norms.mean()) / (raw_norms.std() + 1e-6)

# ── Compute all intermediate results ─────────────────────────────────────────
BITS = [1, 0, 1, 1, 0, 1, 0, 0]
bit_tokens = [f"b{i}={b}" for i, b in enumerate(BITS)]

with torch.no_grad():
    x_parity, parity_targets = parity_sequence(BITS)

    m2_parity   = mamba2_real_recurrence(x_parity, N=N, seed=seed)
    m3_parity   = mamba3_complex_recurrence(x_parity, N=N, theta_scale=math.pi, seed=seed)

    trap_out = trapezoidal_recurrence(x_signal, A_val=-1.0, W_lambda=2.0, N=N, seed=seed)

    siso_out = siso_state_sequence(x_signal, N=N, P=N, seed=seed)
    mimo_out = mimo_state_sequence(x_signal, N=N, P=N, R=2, seed=seed)


# ══════════════════════════════════════════════════════════════════════════════
# § ① Real eigenvalue failure — parity task
# ══════════════════════════════════════════════════════════════════════════════
st.subheader("① Real Eigenvalue Failure  —  The Parity Task")

st.markdown("""
**What is the parity task?**
Given a binary input stream (0s and 1s), output the **running XOR** at each position:
+1 if an odd number of 1s have appeared so far, −1 otherwise.

A 2-neuron recurrent model with complex weights solves parity trivially:
each '1' bit rotates the state by π on the unit circle, flipping the sign.
Each '0' bit leaves the state unchanged.

**Why real eigenvalues fail:** with A_t ∈ (0, 1), the state transition can only
*decay toward zero* — it cannot flip sign via the A matrix alone. The output
therefore cannot reliably alternate between +1 and −1 when '1' bits appear.
""")

col_bits, col_eqs = st.columns([3, 2])
with col_bits:
    bit_colors = ["🟢 1" if b else "⚪ 0" for b in BITS]
    parity_vals = []
    p = 0
    for b in BITS:
        p ^= b
        parity_vals.append("+1" if p else "−1")
    for row in [("Input bit:", bit_colors), ("Parity target:", parity_vals)]:
        st.markdown(f"**{row[0]}**  " + "  ".join(f"`{v}`" for v in row[1]))
with col_eqs:
    st.latex(r"""
\text{parity}_t = \bigoplus_{k=0}^{t} \text{bit}_k
\quad \Rightarrow \quad
y_t^* = \begin{cases} +1 & \text{odd count} \\ -1 & \text{even count} \end{cases}
""")

st.markdown("#### Model outputs vs. parity target")
st.plotly_chart(
    plot_parity_comparison(BITS, parity_targets, m2_parity["outputs"], m3_parity["outputs"], bit_tokens),
    use_container_width=True,
)
st.caption(
    "Mamba-2 (indigo): output wanders without tracking sign alternations — the real-decay "
    "A matrix cannot represent the oscillation. "
    "Mamba-3 (green): complex rotation allows the state to track parity ✓"
)

st.markdown("#### Eigenvalue locus")
st.plotly_chart(
    plot_eigenvalue_locus(
        m2_parity["eigenvalues"],
        m3_parity["eigenvalues_r"],
        m3_parity["eigenvalues_i"],
        bit_tokens,
    ),
    use_container_width=True,
)
st.caption(
    "Mamba-2 eigenvalues (indigo) cluster on the positive real segment — they can only "
    "scale the state, never rotate it. "
    "Mamba-3 eigenvalues (green) distribute inside the unit disk — '1' bits push them "
    "into complex territory, enabling sign flips."
)


# ══════════════════════════════════════════════════════════════════════════════
# § ② Pareto frontier — the achieved result
# ══════════════════════════════════════════════════════════════════════════════
st.divider()
st.subheader("② Pareto Frontier  —  Why the Engineering Is Worth It")

st.markdown("""
The three changes below are not independent performance tricks — they jointly
shift the perplexity vs. state-size Pareto curve. Concretely:

- At every state size, Mamba-3 achieves lower perplexity than Mamba-2.
- **Mamba-3 with N=64 matches or beats Mamba-2 with N=128** in perplexity
  — while running at 2× faster decode throughput (half the state to load/store per step).

Each subsequent section explains one of the three mechanisms responsible.
""")

st.plotly_chart(plot_pareto_frontier(), use_container_width=True)
st.caption(
    "Illustrative of trends from Mamba-3 paper (arXiv:2603.15569, Fig. 3). "
    "Lower-left = better. The crossover arrow shows the key efficiency claim."
)


# ══════════════════════════════════════════════════════════════════════════════
# § ③ Complex eigenvalues via data-dependent RoPE
# ══════════════════════════════════════════════════════════════════════════════
st.divider()
st.subheader("③ Complex Eigenvalues via Data-Dependent RoPE")

st.markdown("""
Mamba-3 extends the state transition with block-diagonal 2×2 rotation matrices:

```
h_t  =  a_t · R(Δ_t · θ_t)  ·  h_{t-1}  +  B · x_t
```

`R(φ)` is a block-diagonal matrix of 2×2 rotations (one per state pair).
`θ_t = W_θ · x_t` is input-dependent — different tokens drive different rotation rates.

Via the **RoPE trick**: the cumulative product of rotations can be absorbed into
the B and C projections directly, leaving the SSD kernel itself unchanged.
This is identical to how Rotary Position Embedding works in transformers — but
here the rotation frequencies are driven by *content*, not *position*.
""")

col_eq_l, col_eq_r = st.columns(2)
with col_eq_l:
    st.latex(r"""
R(\phi) = \begin{bmatrix} \cos\phi & -\sin\phi \\ \sin\phi & \cos\phi \end{bmatrix}
""")
with col_eq_r:
    st.latex(r"""
h_t = a_t\, R(\Delta_t \theta_t)\, h_{t-1} + B\, x_t
""")

st.markdown("#### State trajectory on the unit disk")
step_idx = st.slider(
    "Step  (advance through the bit sequence)", 0, len(BITS) - 1, len(BITS) - 1,
    key="parity_step",
    help="Move forward to watch the hidden state trajectory evolve"
)
st.plotly_chart(
    plot_unit_disk_trajectory(
        m2_parity["hidden_states"], m3_parity["hidden_states"], BITS, step_idx
    ),
    use_container_width=True,
)
st.caption(
    "Each dot = one timestep. Green = bit-1 token, grey = bit-0 token. ★ = current position. "
    "Mamba-2 (left) stays near the real axis. "
    "Mamba-3 (right) circles the unit disk — each bit-1 triggers a rotation."
)

st.markdown("#### Cumulative rotation phase  φ_t[j]")
st.plotly_chart(plot_cumulative_phase(m3_parity["phi_seq"], bit_tokens), use_container_width=True)
st.caption(
    "Each row = one timestep, each column = one frequency pair. "
    "Phase increases only when bit=1 (high-magnitude input) — "
    "bit=0 tokens leave the cumulative phase unchanged (no rotation)."
)

with st.expander("🔍 RoPE trick: how rotations are absorbed into B and C"):
    st.markdown("""
The naive implementation of `h_t = a_t · R_t · h_{t-1} + B · x_t` requires
storing the full rotation state per layer per token — expensive.

Via the RoPE identity (identical to absolute position RoPE in transformers):
```
h_t = a_t · h_{t-1}  +  (∏_{k≤t} Rₖᵀ) · B_t · x_t
y_t = [(∏_{k≤t} Rₖᵀ) · C_t]ᵀ · h_t
```
The cumulative rotation is absorbed into B and C as a post-projection transformation.
The core SSD matmul kernel sees ordinary B and C — no changes to the infrastructure.
""")
    st.latex(r"""
\tilde{B}_t = \left(\prod_{k=0}^{t} R_k^\top\right) B_t, \quad
\tilde{C}_t = \left(\prod_{k=0}^{t} R_k^\top\right) C_t
""")


# ══════════════════════════════════════════════════════════════════════════════
# § ④ Trapezoidal vs. Euler discretization
# ══════════════════════════════════════════════════════════════════════════════
st.divider()
st.subheader("④ Trapezoidal Discretization  —  Implicit Width-2 Convolution")

col_euler, col_trap = st.columns(2)
with col_euler:
    st.markdown("""
**Euler  (Mamba-2):** single-point approximation to the ODE

```
h_t = α_t · h_{t-1}  +  γ_t · B · x_t
```
Each step depends on the **current** input only.
This is why Mamba-2 needs a separate `d_conv=4` depthwise conv
before the SSM — to give adjacent tokens a chance to mix.
""")
with col_trap:
    st.markdown("""
**Trapezoidal  (Mamba-3):** blend of current AND previous input

```
h_t = α_t · h_{t-1}  +  β_t · B · x_{t-1}  +  γ_t · B · x_t
```
The β term carries `x_{t-1}` *inside the recurrence*.  
This is an **implicit width-2 convolution** — making the external
`d_conv=4` layer redundant (removed from the Mamba-3 block).
""")

st.latex(r"""
\lambda_t = \sigma(W_\lambda \cdot x_t), \quad
\beta_t = (1-\lambda_t)\,\Delta_t\,\alpha_t, \quad
\gamma_t = \lambda_t\,\Delta_t
\quad \Rightarrow \quad
\lambda_t \approx 1 \Leftrightarrow \beta_t \approx 0 \text{  (Mamba-2 Euler limit)}
""")

st.markdown("#### λ gate and per-step discretization error  (text input signal)")
st.plotly_chart(
    plot_lambda_vs_discretization_error(
        trap_out["lambda_seq"], trap_out["error_seq"], tokens
    ),
    use_container_width=True,
)
st.caption(
    "Pink dashed: λ gate — near 1 = Euler (Mamba-2), near 0.5 = classical trapezoid. "
    "Red solid: relative error ||h_trap − h_euler|| / ||h_euler|| — "
    "collapses to zero wherever λ≈1, confirming the model can degrade gracefully."
)

with st.expander("🔍 Why does removing the external conv matter?"):
    st.markdown("""
Mamba-1 and Mamba-2 include a depthwise causal 1-D convolution (`d_conv=4`) before the SSM.
It exists to give the SSM a 4-token local view — LTI depthwise convolution is very cheap
but it handles the short-range mixing that pure SSM recurrence (with Euler) misses.

Mamba-3's trapezoidal β-term carries `B_{t-1}·x_{t-1}` directly into the state update.
Combined with learned B/C biases (which add a data-independent mixing component), this
covers the same ground as the external conv — but *inside the recurrence*, with no extra
pass over the sequence. Ablations in the Mamba-3 paper confirm: adding back `d_conv=4`
gives no measurable perplexity improvement (Table 5a).
""")


# ══════════════════════════════════════════════════════════════════════════════
# § ⑤ MIMO state updates + summary table
# ══════════════════════════════════════════════════════════════════════════════
st.divider()
st.subheader("⑤ MIMO  —  Rank-R Updates for GPU Arithmetic Intensity")

col_siso, col_mimo = st.columns(2)
with col_siso:
    st.markdown("""
**SISO (Mamba-2):** rank-1 outer product

```
H_t += outer(b_t, v_t)
     = b_t ⊗ v_t    [N × P]
```
`b_t ∈ R^N`,  `v_t ∈ R^P`

Each update adds exactly 1 rank. Arithmetic intensity ≈ 2× — memory-bound.
GPU reads N·P values from H, adds N×P scalar multiplications, writes back.
""")
with col_mimo:
    st.markdown("""
**MIMO (Mamba-3):** rank-R matmul

```
H_t += B_t @ V_t.T
     = [N×R] @ [R×P]    [N × P]
```
`B_t ∈ R^{N×R}`,  `V_t ∈ R^{P×R}`

Each update adds rank R. Arithmetic intensity ≈ 2R× — compute-bound at R≥4.
Same state size N·P; same memory footprint; tensor cores engaged.
""")

st.latex(r"""
\underbrace{H_t = \alpha H_{t-1} + \mathbf{b}_t \otimes \mathbf{v}_t}_{\text{SISO: rank-1, }\;\approx 2\;\text{ops/byte}}
\qquad \to \qquad
\underbrace{H_t = \alpha H_{t-1} + B_t V_t^\top}_{\text{MIMO: rank-R, }\;\approx 2R\;\text{ops/byte}}
""")

st.markdown("#### Hidden state matrix H after processing the input sequence")
siso_final_step = min(len(tokens) - 1, siso_out["H_seq"].shape[0] - 1)
st.plotly_chart(
    plot_mimo_vs_siso_state(siso_out["H_seq"], mimo_out["H_seq"], step_idx=siso_final_step),
    use_container_width=True,
)
st.caption(
    "Left: SISO final state — repeated rank-1 updates produce a lower nuclear norm (sparser structure). "
    "Right: MIMO (R=2) final state — rank-2 updates fill the N×P matrix more densely. "
    "Both matrices have the same N×P size — MIMO costs no extra memory at inference."
)

with st.expander("🔍 Arithmetic intensity table"):
    st.markdown("""
| Mode | FLOPs per H update | Memory ops (bytes) | ops/byte |
|------|-------------------|--------------------|---------|
| SISO (R=1) | 2·N·P | 4·N·P | ~2 |
| MIMO R=2 | 2·2·N·P | 4·N·P | ~4 |
| MIMO R=4 | 2·4·N·P | 4·N·P | ~8 |
| MIMO R=8 | 2·8·N·P | 4·N·P | ~16 |
| Tensor core threshold | — | — | ~50 |

MIMO at R=4 approaches the range where tensor cores engage.
In practice, the Mamba-3 paper uses R=4 for the best quality/speed tradeoff.
""")

# ── Full arc summary table ────────────────────────────────────────────────────
st.divider()
st.subheader("Arc Summary  —  LSTM → Mamba-1 → Mamba-2 → Mamba-3")

st.markdown("""
| Property | LSTM | Mamba-1 | Mamba-2 / SSD | Mamba-3 |
|----------|:----:|:-------:|:-------------:|:-------:|
| Content-based selection | ✗ | ✓ | ✓ | ✓ |
| Training computation | O(T) sequential | O(T) scan | O(T) chunked matmul | O(T) chunked matmul |
| Tensor core utilisation | ✗ | ✗ (scan) | partial | ✓ (MIMO) |
| Real eigenvalues only | ✓ | ✓ | ✓ | ✗ (complex) |
| Parity / oscillation tasks | ✗ | ✗ | ✗ | ✓ |
| External short conv | ✗ | ✓ (d_conv=4) | ✓ (d_conv=4) | ✗ (internalized via β) |
| KV cache at inference | ✗ | ✗ | ✗ | ✗ |
| State size at inference | O(d_model) | O(N) | O(N·P) | O(N·P) same |
| Relation to attention | separate | Theorem 1 ↔ gated RNN | SSD = masked attention | SSD + complex RoPE |
""")

st.markdown("""
Each generation solves the key limitation of the previous one:
- **LSTM → Mamba-1**: LTI models cannot select content; S6 (selective SSM) can.
- **Mamba-1 → Mamba-2**: Sequential scan is memory-bound; SSD duality enables chunked matmuls.
- **Mamba-2 → Mamba-3**: Real eigenvalues cannot oscillate; complex RoPE enables rotation dynamics.
""")

with st.expander("📐 Complete Mamba-3 recurrence reference"):
    st.markdown("### Full recurrence (trapezoidal + complex)")
    st.latex(r"""
h_t = \alpha_t\,R(\Delta_t\theta_t)\,h_{t-1}
    + \beta_t\,\tilde{B}_{t-1}\,x_{t-1}
    + \gamma_t\,\tilde{B}_t\,x_t, \quad
y_t = \tilde{C}_t^\top h_t
""")
    st.markdown("### Scalar parameters")
    st.latex(r"""
\alpha_t = e^{\Delta_t A}, \quad
\lambda_t = \sigma(W_\lambda x_t), \quad
\beta_t = (1-\lambda_t)\Delta_t\alpha_t, \quad
\gamma_t = \lambda_t\Delta_t
""")
    st.markdown("### Rotation")
    st.latex(r"""
R(\phi) \in \mathbb{R}^{N\times N}:\;
\text{block-diag}\{R_2(\phi_j)\}_{j=1}^{N/2}, \quad
R_2(\phi) = \begin{pmatrix}\cos\phi & -\sin\phi \\ \sin\phi & \cos\phi\end{pmatrix}
""")
    st.markdown("### MIMO state update")
    st.latex(r"""
H_t = \alpha_t H_{t-1} + B_t^{(R)} V_t^{(R)\top}, \quad
B_t^{(R)} \in \mathbb{R}^{N\times R},\;
V_t^{(R)} \in \mathbb{R}^{P\times R}
""")

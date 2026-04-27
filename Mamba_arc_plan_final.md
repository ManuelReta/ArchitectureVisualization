# Mamba Arc Visualization — Final Plan

*Produced by running a systematic critique of v1 (`Mamba_arc_plan_v1.md`) and rebuilding.*  
*Critique is embedded inline, driving each change.*

---

## Part 1 — Critique of v1

### C1 — Section ordering in p09 is backwards

v1 opens p09 with arithmetic intensity and ops/byte ratios (§①). This is an engineering observation
that only makes sense if the viewer first understands *what* the semiseparable matrix IS. A user who
has never seen the SSD formulation will not understand why chunked matmuls are the solution before
seeing the problem geometrically. **Fix:** lead with the math (semiseparable matrix, 1-SS mask,
duality), deliver the engineering payoff *after* the conceptual foundation is established.

### C2 — "Why each model was needed" lives only in the critique doc

v1 proposes `Mamba_arc_critique.md` as the home for the full-prose narrative. This is a developer
reference file that most users of the visualization will never open. **The pages themselves must carry
the narrative.** Each page needs a visible prose section (not hidden in an expander) that explains
what problem the model was designed to fix and why the previous model was insufficient. If this prose
is only in a repo-root `.md` file, the arc is invisible to the actual audience.

**Fix:** embed a brief "Why this model?" narrative box at the top of each Mamba page. Keep the
`.md` as a developer reference, but do not treat it as a substitute for in-page text.

### C3 — Pretrained weights panel is orphaned in §⑤ of p09

Placing the learned Δ distribution as the final section of p09 makes it feel like an afterthought
appended after the main content. It is also structurally disconnected: sections ①–④ use scratch
weights, then section ⑤ suddenly switches data source without narrative motivation. **Fix:** move
the pretrained panel to section ①, as the opening *motivation*. Show the distribution of learned Δ
values first ("real trained models develop this diversity"), then explain how the semiseparable
structure enables the training that produces those weights.

### C4 — The parity task in p10 is not self-contained

v1 assumes the viewer knows what the parity task is and why real eigenvalues should fail it. The plan
says "expected output: running XOR" and immediately shows trajectories, with no setup. A viewer
unfamiliar with the task will not understand what they are looking at. **Fix:** add a two-sentence
"What is parity?" setup before the demo: what the input is, what the correct output is, and why it
requires the hidden state to track sign alternations (which real-valued decay cannot do).

### C5 — The standalone constraint is violated in p09 §③

v1 says "this visualization lives aside from the transformer vis" but then uses attention notation
(`Q`, `K`, `V`, `softmax`) as the primary explanatory frame for the SSD duality in §③ without any
setup. A user who opens p09 without having gone through p01–p05 will be lost, not helped, by seeing
`Y = (L ∘ QKᵀ)V` without context. **Fix:** add a one-paragraph self-contained explanation of what
masked attention *is* (for viewers who skipped the transformer pages) before invoking the duality.
The duality should illuminate the SSM, not require prior transformer knowledge to understand it.

### C6 — Deliverable D (bridge) is too weak

A hidden `st.expander` at the bottom of page 08 is easily missed and does not constitute a real
narrative bridge. Users close pages without opening expanders. **Fix:** replace with a visible
`st.info()` callout containing two bullet points (what Mamba-1 cannot do at scale) and a clearly
visible `st.page_link()` button to page 09. Same treatment in reverse at the top of p09 and p10.

### C7 — All new math goes into `scratch_ssm.py` — file becomes incoherent

v1 proposes appending Mamba-2 and Mamba-3 math into the existing `core/scratch_ssm.py`, which already
covers Mamba-1 only. Adding semiseparable matrices, SSD block decomposition, complex rotations, and
MIMO recurrences to that file would make it a 600-line monolith harder to navigate than the three
papers it covers. **Fix:** split into one math file per generation:
- `core/scratch_ssm.py` — Mamba-1 only (already done, do NOT touch)
- `core/scratch_ssd.py` — Mamba-2/SSD math (new)
- `core/scratch_mamba3.py` — Mamba-3 math (new)

Same split for visualizations: `viz/ssm_viz.py` (done), `viz/ssd_viz.py` (new), `viz/mamba3_viz.py`
(new).

### C8 — Pareto frontier in p10 §⑤ is anticlimactic

Ending with a static hardcoded chart summarizing published paper numbers is a weak closer for a
page that contains genuinely dramatic live demonstrations (parity trajectory, unit disk animation).
The Pareto chart is a summary slide, not a revelation. **Fix:** move Pareto to §② of p10 (right
after the failure demo, as the motivation for why Mamba-3 was worth building). End the page instead
with the MIMO state comparison and an "efficiency by design" summary — something live and
model-computed, not hardcoded from a figure.

### C9 — No shared controls across pages 08–10

v1 treats each page as independent. But the most compelling teaching moment is running the *same
input* through Mamba-1, Mamba-2, and Mamba-3 and watching how the hidden state changes. The plan
does not establish shared sidebar conventions (same N, same seed, same text input) across pages.
**Fix:** document that pages 08–10 use identical sidebar control names (keyed with a shared prefix)
so a user with two browser tabs open can control both from the same input. This requires only a
naming convention, not shared state.

### C10 — `viz/ssm_viz.py` split was not proposed

v1 proposes appending 9 new figure functions to `viz/ssm_viz.py`, which is already ~600 lines. This
is the same coherence problem as C7 for code. Addressed by the split in C7's fix.

---

## Part 2 — Why Each Model Was Needed (full prose)

*This section belongs embedded in each page's header, and also lives here as the canonical reference.*

### Why Mamba-1 (2023)

Before Mamba, structured state space models (S4, S5, H3) were already promising for audio and long
sequences because their recurrence was computable in parallel via global convolution. But they were
**time-invariant**: A, B, C were fixed constants regardless of what tokens the model was reading.
This meant the model could track *position* but not *content* — it could not selectively pay
attention to one token over another based on what that token said. The Selective Copying benchmark
made this failure mode concrete: scatter signal tokens among noise tokens with variable spacing,
and LTI models essentially guess.

Mamba-1 fixed this with the S6 algorithm: make B, C, and Δ functions of the current input
(`B_t = W_B · x_t`, etc.). Now the model can choose, per token, how strongly to update its state
(via Δ), what to write (via B), and what to read (via C). Theorem 1 shows this is not magic:
at N=1, selective SSM is mathematically identical to a gated RNN (`h_t = (1−g)h_{t-1} + g·x_t`).
The gate IS the continuous step-size Δ.

The limitation Mamba-1 left open: the hardware-aware parallel scan it uses for training has
**low arithmetic intensity** — approximately 2.5 multiply-adds per byte of memory moved. Modern
GPUs achieve peak performance above 50 multiply-adds per byte. Mamba-1 therefore trains at a
fraction of available hardware throughput. The scan is also strictly sequential per chunk, making
it harder to express as batched matrix multiplications.

### Why Mamba-2 / SSD (2024)

The SSD paper ("Transformers are SSMs") made a structural observation: if you restrict A to
scalar-times-identity (one scalar `a_t` per head instead of a diagonal vector), the entire
recurrence can be written as a single matrix product `Y = M·X` where M is an *N-semiseparable*
matrix. Semiseparable matrices have a specific structure: every off-diagonal sub-block has rank ≤ N.
This is not a lossy approximation — it is exact. And it means:

1. The computation `Y = (L ∘ CB^T)·X` looks exactly like masked attention: L is the causal
   decay mask, CB^T is the kernel gram matrix, X is the value matrix. The SSD is literally
   a form of attention with a data-dependent exponential decay mask instead of softmax normalization.

2. This form invites a **chunked algorithm**: compute diagonal blocks (intra-chunk) via the
   quadratic attention form (batched matmul — GPU-friendly), and off-diagonal blocks (inter-chunk)
   via a short scalar scan over chunk count C, where C << T. The scan bottleneck is reduced from
   O(T) to O(C), and the bulk of computation is matmuls that tensor cores can execute efficiently.

The tradeoff: restricting A to scalar-times-identity is less expressive than Mamba-1's full
diagonal A. But in practice, the efficiency gain (2–8× faster training, matches FlashAttention
throughput for sequences ≥ 2K) more than compensates. A second, deeper limitation remained hidden:
with real-valued scalar A, all eigenvalues of the state transition lie on the positive real segment
[0,1]. This means the hidden state can only **decay monotonically** — it can approximate low-pass
filters, but cannot represent oscillations, sign alternations, or periodic patterns.

### Why Mamba-3 (2026)

The real-eigenvalue constraint was not a minor corner case. It caused Mamba-2 to fail a
first-principles test: **parity tracking**. Given a binary input sequence, the model must output
+1 if the running XOR is 1 and −1 if it is 0. A 2D hidden state with a rotation matrix (`R(θ)`,
rotating by θ per step) solves parity trivially — the state traces a circle on the unit disk,
flipping the sign every time a 1 appears. A real-valued scalar state cannot do this: `a_t · h_{t-1}`
can only shrink h toward zero; it cannot flip its sign. Mamba-2 therefore fails parity even with
large state dimensions.

Mamba-3 fixes this with three simultaneous changes:

**1. Complex eigenvalues via data-dependent RoPE.** The continuous SSM is extended to complex-valued
hidden states, but the imaginary part is implemented as block-diagonal 2×2 rotation matrices applied
to pairs of real state dimensions. Via the RoPE trick (the same cumulative-rotation identity used in
positional encoding), these rotations can be absorbed into the B and C projections — the core SSD
kernel is unchanged, only B and C carry an extra "rotate by accumulated phase" step. This is
data-dependent: `θ_t = W_θ · x_t`, so different tokens rotate the state at different rates.

**2. Exponential-trapezoidal discretization.** Mamba-1 and Mamba-2 both use the Euler (single-point)
approximation to the continuous ODE: `h_t ≈ e^{ΔA} h_{t-1} + Δ·B_t·x_t`. Mamba-3 replaces this
with the trapezoidal rule: blend the current and previous input terms with a learned weight `λ_t`.
The result is that each state update carries a fingerprint of two adjacent tokens, not one. This is
mathematically equivalent to an implicit width-2 convolution *inside the recurrence*, making the
explicit short causal convolution (`d_conv=4`) of Mamba-1/2 redundant. The external conv is removed
from the block entirely.

**3. MIMO projections.** Mamba-1/2 use rank-1 outer-product state updates: `h_t += b_t ⊗ x_t`
where b_t ∈ R^N and x_t ∈ R^P is a rank-1 outer product. This has arithmetic intensity ~2× (two
FLOPs per element), which is memory-bound on any modern GPU. MIMO generalizes to rank-R:
`B_t ∈ R^{N×R}`, `X_t ∈ R^{P×R}`, so the update becomes `h_t += B_t @ X_t^T`, a genuine matrix
multiply. With R=4, arithmetic intensity scales by R — the operation becomes compute-bound and
tensor cores can be utilized, at no increase in state size N×P.

Together, these three changes advance the Pareto frontier: Mamba-3 with N=64 matches Mamba-2 with
N=128 in perplexity, at 2× faster decode throughput.

---

## Part 3 — Revised Plan

### Narrative arc (unchanged from v1, but now enforced in-page)

```
LSTM (p06)
  sequential, fixed hidden state, gates ← already exists

Mamba-1 (p08) — already complete
  opens with: "LSTM gates = selective SSM at N=1 (Theorem 1)"
  core: S4 LTI → S6 selective, recurrence ↔ convolution
  closes with: visible st.info "Two problems remain: training speed + real eigenvalues"
              + st.page_link to p09

Mamba-2 / SSD (p09) — NEW
  opens with: one-paragraph "why Mamba-2?" prose + backward link to p08
  core: semiseparable matrix → SSD duality → block decomposition
  closes with: visible "One remaining problem: real eigenvalues + parity"
              + st.page_link to p10

Mamba-3 (p10) — NEW
  opens with: "parity failure" motivation before first chart
  core: complex eigenvalues → trapezoidal → MIMO → Pareto
  closes with: full-arc summary comparison table (LSTM / Mamba-1 / Mamba-2 / Mamba-3)
```

---

### File layout (revised from C7/C10)

```
core/
  scratch_ssm.py      ← Mamba-1  (do NOT touch)
  scratch_ssd.py      ← Mamba-2 / SSD math  (NEW)
  scratch_mamba3.py   ← Mamba-3 math  (NEW)
  pretrained.py       ← extend with optional load_mamba1()

viz/
  ssm_viz.py          ← Mamba-1  (do NOT touch)
  ssd_viz.py          ← Mamba-2 figures  (NEW)
  mamba3_viz.py       ← Mamba-3 figures  (NEW)

pages/
  08_mamba_ssm.py     ← add visible bridge callout only, no new sections
  09_mamba2_ssd.py    ← NEW
  10_mamba3.py        ← NEW
```

---

### Sidebar control naming convention (from C9)

Pages 08–10 use identical sidebar `key=` strings for shared controls:

```python
N          = st.sidebar.slider("State size N",  key="ssm_N")
seed       = st.sidebar.selectbox("Seed",       key="ssm_seed")
text       = st.text_input("Input text",        key="ssm_text")
```

A user with two tabs open sees identical controls responding to the same input, making the Mamba-1
vs Mamba-2 hidden-state difference directly comparable.

---

### Deliverable A — `Mamba_arc_plan_v1.md` ✅ (already written)

Developer reference. Contains the original plan for traceability.

---

### Deliverable B — `pages/09_mamba2_ssd.py` (NEW, sections reordered from v1)

The sections now run math-first, engineering-payoff second:

---

#### Page 09 header (from C2 fix)

```
"Why Mamba-2?
Mamba-1 solves content-based selection, but its hardware-aware scan has low
arithmetic intensity — it cannot saturate GPU tensor cores. Mamba-2 re-derives
the recurrence as a matrix operation, enabling chunked matmul-based training
that is 2–8× faster. The key insight: restrict A to scalar-times-identity and
the full sequence transformation becomes a semiseparable matrix multiply."
```

Followed by backward link: `st.caption("← Page 08 introduced S4/S6 and discretization")`

---

#### § ①  Learned Δ distribution — the motivating preview (moved from §⑤, from C3 fix)

*What trained models actually learn before we explain the math.*

Load `state-spaces/mamba-130m` with `try/except`.  
Extract `A_log` (shape `[n_heads, d_state]`) and `dt_proj.bias` from block 0.  
Plot: two panels —  
- Left: histogram of `exp(A_log.mean(dim=-1))` across all 16 state dims → decay values  
- Right: histogram of softplus-transformed Δ bias values  

Annotation: heads with Δ ≈ 0 retain long context; heads with large Δ are local.  
Label: `"Source: state-spaces/mamba-130m (pretrained). Showing block 0 only."` /
       `"[Random weights shown — mamba-130m unavailable]"` on fallback.

This answers *before* the theory: "real trained models develop diverse memory horizons."

---

#### § ②  The semiseparable matrix M  `(T,T)`

Build `M = SSS(A_seq, B_seq, C_seq)` for T=8 demo sequence.  
Heatmap of M (full 8×8, lower-triangular).  
Side-by-side: M, the 1-semiseparable mask L = `1SS(a_seq)`.  
Caption: "Every sub-block on or below the diagonal has rank ≤ N. This is the structure
that SSMs and masked attention secretly share."

New function in `core/scratch_ssd.py`:
- `build_semiseparable_matrix(A_seq, B_seq, C_seq)` → `(T,T)`
- `build_1ss_mask(a_seq)` → `(T,T)` lower-triangular L

New figures in `viz/ssd_viz.py`:
- `plot_semiseparable_matrix(M, tokens)` — heatmap with rank annotation
- `plot_1ss_mask_comparison(M, L, tokens)` — M and L side-by-side

---

#### § ③  SSD = masked kernel attention  (from C5 fix: self-contained attention intro)

**Self-contained attention note (one paragraph for viewers who skipped p01–05):**
> "Attention computes `Y = softmax(QKᵀ / √d) · V`: each output token is a weighted sum of
> value vectors, where weights come from how similar each query is to each key. Masked attention
> replaces the softmax with any lower-triangular mask — here, a data-dependent exponential decay."

Then: compute SSD two ways for the same T=8 demo sequence:
1. Via full M matrix: `y = M · x`
2. Via attention form: `Y = (L ∘ CB^T) · X`

Overlay chart: outputs identical (max error < 1e-4).  
Three-panel side-by-side: causal (binary) mask / softmax weights / SSD L mask.  
Key caption: "The SSD L mask is NOT normalized row-wise (no softmax), but it IS input-dependent
(unlike a fixed causal mask). This is exactly where SSMs sit between RNNs and Transformers."

New function in `core/scratch_ssd.py`:
- `ssd_quadratic(X, A_seq, B_seq, C_seq)` → output and M matrix

New figures in `viz/ssd_viz.py`:
- `plot_ssd_vs_attention(ssd_out, attn_out, tokens)` — overlay with error annotation
- `plot_mask_comparison(causal_mask, softmax_weights, ssd_L, tokens)` — 3-panel

---

#### § ④  Block decomposition (why it's GPU-efficient)

*Only now does the engineering payoff appear — viewers understand what is being chunked.*

Colorize the 8×8 M heatmap: diagonal blocks bright (intra-chunk, computed via §③'s quadratic form),
off-diagonal blocks muted (inter-chunk, rank-1 via chunk-boundary states).  
Sidebar slider: block size Q (2, 4, 8 for the T=8 demo).  
Table: FLOPs per mode (recurrence T·N² / quadratic T²·N / chunked T·N·Q) at current N, T, Q.

Caption: "Diagonal blocks run as dense matmuls — tensor core utilizable. Cross-chunk information
flows through a scalar SSM over C = T/Q chunk states. When C << T, the scan is cheap."

New figures in `viz/ssd_viz.py`:
- `plot_block_decomposition(M, block_size, tokens)` — colored diagonal/off-diagonal

---

#### § ⑤  Arithmetic intensity and the speedup

*Now the ops/byte argument lands correctly because viewers understand what operations are being done.*

Bar chart: ops per byte for (a) Mamba-1 scan, (b) SSD chunked matmul, (c) FlashAttention.  
Annotate: GPU tensor core threshold (~50 ops/byte).  
Static caption with Mamba-2 paper speedup figures (2–8× over Mamba-1 scan; matches FlashAttention
throughput for T ≥ 2K).

Closing callout (from C6 fix):
```python
st.info(
    "One limitation remains: restricting A to scalar-times-identity forces all eigenvalues "
    "onto the positive real line [0,1]. The hidden state can only decay — it cannot oscillate. "
    "This breaks tasks that require sign-alternating patterns."
)
st.page_link("pages/10_mamba3.py", label="→ Page 10: Mamba-3 and complex eigenvalues")
```

---

### Deliverable C — `pages/10_mamba3.py` (NEW, sections reordered from v1)

---

#### Page 10 header (from C2 fix)

```
"Why Mamba-3?
Mamba-2 introduced the SSD duality and hardware-efficient training, but its state
transition A is restricted to real-valued scalars. This prevents the hidden state from
oscillating — a property required for any task involving parity, periodicity, or sign
alternation. Mamba-3 removes this restriction with three orthogonal changes: complex
eigenvalues (via data-dependent RoPE), trapezoidal discretization, and MIMO projections."
```

Followed by backward link: `st.caption("← Page 09 showed WHY SSD needs efficient matmul form")`

---

#### § ①  Real eigenvalue failure — parity task  (from C4 fix: setup first)

**Task setup (two sentences before any chart):**
> "The parity task: given a binary input stream (0s and 1s), output the running XOR —
> +1 if an odd number of 1s have appeared, −1 otherwise. Even a 2-neuron recurrent network
> with complex weights solves this trivially. A real-valued decay state cannot."

Input: `bits = [1, 0, 1, 1, 0, 1, 0, 0]`, displayed as a colored bar chart.  
Expected output: running XOR `[+1, +1, 0, +1, +1, 0, 0, 0]`.  
Run Mamba-2 (real A) on this input. Hidden state trajectory for one state pair → projected to 2D.  
Plot: trajectory on a scatter plot (real axis only, collapses to 1D), then compare to expected output.  
Eigenvalue locus: scatter of `exp(A_log)` values — all on positive real segment.

New functions in `core/scratch_mamba3.py`:
- `parity_sequence(bits)` → `(L,)` tensor `{+1, −1}`
- `mamba2_real_recurrence(x, A, B, C)` → hidden states reusing scratch_ssm internals

---

#### § ②  Pareto frontier — the motivation for all three Mamba-3 changes  (moved from §⑤)

*Show the payoff BEFORE the mechanism, so each subsequent section answers "how was this achieved?"*

Static plot reproducing Mamba-3 paper Figure 3 data:  
- X-axis: d_state ∈ {16, 32, 64, 128}  
- Y-axis: perplexity (lower is better)  
- Three curves: Mamba-2 / Mamba-3 SISO / Mamba-3 MIMO  

Annotate crossover: "Mamba-3 N=64 < Mamba-2 N=128 in perplexity AND at 2× faster decode."  
Caption: "The next three sections explain each of the three changes that achieve this."

---

#### § ③  Complex eigenvalues via data-dependent RoPE

Same bit-sequence input (maintaining continuity from §①).  
Show `R_t` representation: block-diagonal 2×2 rotation matrix, angles = `Δ_t · θ_t[j]`.  
Plot: cumulative phase `φ_t = Σ Δᵢ θ[j]` as `(L, N/2)` heatmap — each channel oscillates at its own rate.  
Hidden state trajectory on unit disk — animate with a step slider (1–8): one "1" bit rotates by ~π, "0" bits leave it unchanged.  
Side-by-side locus: Mamba-2 (positive real axis) vs. Mamba-3 (distributed around unit disk interior).

New functions in `core/scratch_mamba3.py`:
- `mamba3_complex_recurrence(x, A, B, C, theta, delta)` → hidden states with rotation
- `compute_cumulative_phase(theta_seq, delta_seq)` → `(L, N//2)`

New figures in `viz/mamba3_viz.py`:
- `plot_eigenvalue_locus(real_eigs, complex_eigs)` — split unit disk scatter
- `plot_cumulative_phase(phi_seq, token_labels)` — `(T, N/2)` heatmap
- `plot_unit_disk_trajectory(traj_real, traj_complex, step_idx)` — animated via slider

---

#### § ④  Trapezoidal vs. Euler discretization

*Connects to the removal of the external short convolution.*

Input: same x_signal from embedding norms (maintaining page convention).  
Formulas shown inline: Euler `h_t = α_t h_{t-1} + γ_t B_t x_t` vs. Trapezoidal
`h_t = α_t h_{t-1} + β_t B_{t-1}x_{t-1} + γ_t B_t x_t`.

Dual-axis chart:
- Primary y: λ gate values `(T,)` — sigmoid-activated, near 1 → Mamba-2 Euler; near 0 → weights previous input
- Secondary y: per-step relative error `||h_trap − h_euler|| / ||h_euler||`

Annotation at peaks: "Large errors where λ≪1 — the previous input carries significant weight here."
Where λ≈1, error line collapses to zero: "Model degrades gracefully to Mamba-2 where Euler is sufficient."

Side caption: "Because β_t carries B_{t-1}x_{t-1} inside the recurrence, the external short causal
conv (d_conv=4) of Mamba-1/2 is now redundant and is removed from the block."

New functions in `core/scratch_mamba3.py`:
- `trapezoidal_recurrence(x, A, W_lambda)` → `{h_trap, h_euler, lambda_seq, error_seq}`

New figures in `viz/mamba3_viz.py`:
- `plot_lambda_vs_discretization_error(lambda_seq, error_seq, tokens)` — dual-axis

---

#### § ⑤  MIMO: rank-1 outer product → rank-R matmul

*Ends the page with live model-computed content, not a static chart (from C8 fix).*

Header: "MIMO turns the memory-bound outer product into a compute-bound matmul."

Show hidden state `H` `(N=4, P=4)` heatmap after a SISO (R=1) outer-product update.  
Run MIMO with R=2 on the same input.  
Side-by-side `(N, P)` heatmaps — SISO shows single-column rank structure; MIMO state space filled more densely.  

Arithmetic intensity table:
| Mode | FLOPs/byte | Tensor core? |
|------|-----------|-------------|
| SISO outer product | ~2.5 | ❌ |
| MIMO R=2 | ~5 | partial |
| MIMO R=4 | ~10 | ✅ |

Closing: full-arc summary table visible at the bottom of the page:

| Property | LSTM | Mamba-1 | Mamba-2/SSD | Mamba-3 |
|----------|------|---------|------------|---------|
| Content-based selection | ✗ | ✓ | ✓ | ✓ |
| Training: linear scan | sequential | scan | chunked matmul | chunked matmul |
| Parallelism | ✗ | partial | ✓ | ✓ |
| Real eigenvalues only | ✓ | ✓ | ✓ | ✗ (complex) |
| Parity / oscillation tasks | ✗ | ✗ | ✗ | ✓ |
| External short conv | ✗ | ✓ | ✓ | ✗ (internalized) |
| KV cache at inference | ✗ | ✗ | ✗ | ✗ |
| State size at inference | O(N) | O(N) | O(N) | O(N) |

New figures in `viz/mamba3_viz.py`:
- `plot_mimo_vs_siso_state(H_siso, H_mimo)` — `(N,P)` heatmap pair with rank annotation

---

### Deliverable D — Bridge edits to `pages/08_mamba_ssm.py` (from C6 fix)

Replace the `st.expander` approach with a visible callout at the BOTTOM of the "⑤ Mamba Block"
section (NOT at the very end of the file which might not be seen):

```python
st.divider()
st.info(
    "**Two problems remain at scale:**\n"
    "- The hardware-aware scan has ~2.5 ops/byte — far below GPU tensor core threshold.\n"
    "- Restricting A to real-valued scalars prevents oscillating hidden states "
    "(fails parity and any sign-alternating task)."
)
st.page_link("pages/09_mamba2_ssd.py",
             label="→ Page 09: Mamba-2/SSD  —  matrix form and GPU efficiency",
             icon="⚡")
```

---

### Files to create / modify

| File | Action | Notes |
|------|--------|-------|
| `Mamba_arc_plan_v1.md` | CREATED ✅ | Original plan, for traceability |
| `Mamba_arc_plan_final.md` | CREATED ✅ | This document |
| `core/scratch_ssd.py` | CREATE | Mamba-2 math: semiseparable matrix, 1SS mask, ssd_quadratic |
| `core/scratch_mamba3.py` | CREATE | Mamba-3 math: complex recurrence, trapezoidal, parity |
| `core/pretrained.py` | EXTEND | Add optional `load_mamba1()` with try/except |
| `viz/ssd_viz.py` | CREATE | 5 figure functions for Mamba-2 page |
| `viz/mamba3_viz.py` | CREATE | 5 figure functions for Mamba-3 page |
| `pages/09_mamba2_ssd.py` | CREATE | 5-section Mamba-2 page |
| `pages/10_mamba3.py` | CREATE | 5-section Mamba-3 page |
| `pages/08_mamba_ssm.py` | MINOR EDIT | Replace expander with visible info + page_link |
| `core/scratch_ssm.py` | NO CHANGE | Mamba-1 only, already done |
| `viz/ssm_viz.py` | NO CHANGE | Mamba-1 only, already done |
| `requirements.txt` | NO CHANGE | mamba-130m: optional, documented in-page |

---

### Verification checklist

1. `streamlit run app.py` — pages 08, 09, 10 load without import error (no CUDA required)
2. Page 08: visible `st.info` + `st.page_link` callout renders at bottom of §⑤
3. Page 09: mamba-130m fallback — page renders with random-weight histogram when model unavailable
4. Page 09 §③: SSD vs. attention overlay max error < 1e-4 on T=8 demo sequence
5. Page 10 §①: parity task setup text appears before any chart; Mamba-2 real trajectory stays on x-axis
6. Page 10 §③: unit disk trajectory slider (step 1–8) animates correctly; "1" bits produce visible rotation
7. Read independently: open p09 with no prior pages — attention intro paragraph is self-sufficient
8. Shared sidebar keys: `ssm_N`, `ssm_seed`, `ssm_text` used identically in p08/09/10
9. Read full arc 06 → 08 → 09 → 10: each page closes with visible summary of limitation + page_link forward
10. Final table on p10 matches architectural facts (no pretrained inference needed)

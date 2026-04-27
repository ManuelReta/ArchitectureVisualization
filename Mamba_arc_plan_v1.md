# Mamba Arc Visualization — Plan v1

*Original plan as formulated after reading all existing pages, context docs, and pretrained-weights research.*

---

## Context snapshot

### What already exists
- `pages/08_mamba_ssm.py` — **fully implemented**: S4 discretization sweep, S6 selection heatmaps,
  Selective Copying demo, Theorem 1 gating dual-axis chart, Mamba block diagram. Nothing here needs to
  be replanned.
- `core/scratch_ssm.py` — has `discretize`, `ssm_recurrence`, `ssm_convolution`, `selective_ssm`,
  `gated_rnn_sequence`, `init_ssm_params`.
- `viz/ssm_viz.py` — has all 10 visualization functions.
- `Mamba2_SSD_context.md` and `Mamba3_context.md` — complete reference material with no corresponding
  pages.

### The gap
Page 08 tells a solid Mamba-1 story, but the arc from Mamba-1 → Mamba-2 → Mamba-3 is broken.
Two context files exist with no visualization pages. The LSTM and Transformer pages have no explicit
narrative bridge to Mamba.

---

## Narrative arc

```
LSTM (p06)
  sequential, fixed hidden state, gating

Mamba-1 (p08) — already complete
  bridges from LSTM via Theorem 1 (gated RNN = S6 at N=1)
  S4 (LTI) → S6 (selective), recurrence ↔ convolution, block
  ends: "But Mamba-1's scan is O(TN²). Can we do better?"

Mamba-2 / SSD (p09) — NEW
  bridges: "Yes — via the duality with masked attention"
  semiseparable matrix M, 1-SS mask L, SSD = masked attention
  block decomposition makes it GPU-efficient
  ends: "But real eigenvalues limit expressivity for state-tracking tasks"

Mamba-3 (p10) — NEW
  bridges: "Complex eigenvalues fix state tracking"
  parity task failure demo, RoPE trick, trapezoidal, MIMO
  Pareto comparison closes the loop
```

---

## Pretrained weights — decision

| Model | Available | Size | CPU-safe | Pedagogical value |
|-------|-----------|------|----------|-------------------|
| `mamba-130m` (Mamba-1) | ✅ HuggingFace | ~500 MB | ✅ via HF transformers pure-PyTorch | Δ/A distribution only |
| `mamba2-130m` (Mamba-2) | ✅ HuggingFace | ~500 MB | ✅ | Minimal — extraction complex |
| Mamba-3 any size | ❌ code only | — | — | None |

**Decision:** Use `mamba-130m` for **one panel only** — a histogram of learned Δ decay values
across all state dimensions, which shows head diversity (slow vs. fast decay) that scratch weights
cannot fake. Wrap in `try/except`; page degrades gracefully. Do NOT add to `requirements.txt`.
No pretrained weights for pages 09 or 10.

---

## Deliverables

### A — `Mamba_arc_critique.md` (workspace root)

Prose document. Four sections:
1. What page 08 does well
2. The narrative dead-end it creates
3. Why each model was needed (full prose, all three generations)
4. Section outline for pages 09 and 10

### B — `pages/09_mamba2_ssd.py` (NEW)

Five sections, 9-step page pattern:

**① Why Mamba-1's scan is the bottleneck**  
Arithmetic intensity (~2.5 ops/byte) vs. GPU tensor core requirements (≥50 ops/byte).  
Bar chart: compute vs. memory operations for scan vs. matmul.  
Bridge question: "What if the recurrence could be written as a matrix multiply?"

**② The semiseparable matrix M** `(T,T)`  
Build `M = SSS(A, B, C)` for T=8 demo sequence.  
Heatmap — lower-triangular, rank-N visible in sub-blocks.  
Side-by-side with the 1-SS mask L.

**③ SSD = masked kernel attention** `Y = (L ∘ QKᵀ)V`  
Compute SSD two ways: M matrix multiply AND attention form.  
Overlay proves numerical equivalence (max error < 1e-4).  
Three views: causal mask / softmax attention / SSD L mask.

**④ Block decomposition of M**  
Colorize diagonal (intra-chunk) vs. off-diagonal (inter-chunk) blocks on heatmap.  
Caption: diagonal runs as batched matmul; inter-chunk state scan over C << T chunks only.

**⑤ Learned Δ distribution (pretrained panel)**  
Load `mamba-130m` with `try/except`. Extract `A_log` and `dt_proj.weight` from one block.  
Histogram of decay values across state dimensions.  
Label: "Pretrained `state-spaces/mamba-130m` — degrades to random weights if unavailable."

New math → `core/scratch_ssm.py`:
- `build_semiseparable_matrix(A_seq, B_seq, C_seq)` → `(T,T)`
- `build_1ss_mask(a_seq)` → lower-triangular L
- `ssd_quadratic(X, A, B, C)` → SSD output via M

New figures → `viz/ssm_viz.py`:
- `plot_semiseparable_matrix(M, tokens)`
- `plot_1ss_mask_comparison(L, tokens)`
- `plot_ssd_vs_attention(ssd_out, attn_out, tokens)`
- `plot_block_decomposition(M, block_size, tokens)`
- `plot_decay_distribution(A_bar_vals, source_label)`

### C — `pages/10_mamba3.py` (NEW)

Five sections:

**① Real eigenvalue failure — parity task**  
Bit sequence `[1, 0, 1, 1, 0, 1, 0, 0]`, expected output: running XOR.  
Mamba-2 (real A) hidden state projected to 2D — stays on real axis.  
Eigenvalue locus: points cluster on positive real segment `[0,1]`.

**② Complex eigenvalues via data-dependent RoPE**  
Same bit sequence. Show cumulative phase `φ_t` as `(T, N/2)` heatmap.  
Hidden state trajectory on unit disk — circles with each "1" bit.  
Eigenvalue locus now distributes around interior of unit disk.

**③ Trapezoidal vs. Euler discretization**  
Dual-axis: λ gate `(T,)` on primary axis (near 1 → Mamba-2 Euler, near 0 → weights prev input).  
Per-step relative error `||h_trap − h_euler|| / ||h||` on secondary axis.  
Annotation: "Where λ≈1, error collapses — model degrades to Mamba-2 where needed."

**④ MIMO: rank-1 outer product → rank-R matmul**  
Hidden state `H` `(N=4, P=4)` heatmap after SISO outer-product update.  
MIMO with R=2 on same input — state fills more of N×P matrix.  
Caption: "MIMO turns memory-bound outer product into GPU-friendly matmul at no extra state cost."

**⑤ Pareto frontier**  
Static plot from Mamba-3 paper Figure 3 data: perplexity vs. state size.  
Mamba-2 vs. Mamba-3 SISO vs. Mamba-3 MIMO curves.  
Annotate crossover: "Mamba-3 N=64 beats Mamba-2 N=128 at 2× faster decode."

New math → `core/scratch_ssm.py`:
- `mamba3_complex_step(h, x_t, a_t, b_t, c_t, theta_t, delta_t, phi_prev)`
- `trapezoidal_recurrence(x, A, W_lambda)` — full sequence with β/γ
- `parity_sequence(bits)` → `(L,)` tensor `{+1, −1}`

New figures → `viz/ssm_viz.py`:
- `plot_eigenvalue_locus(eigenvalues, title)`
- `plot_cumulative_phase(phi_seq, tokens)`
- `plot_lambda_vs_error(lambda_seq, trap_err, tokens)`
- `plot_mimo_vs_siso_state(H_siso, H_mimo)`
- `plot_pareto_frontier()`

### D — Bridge at bottom of `pages/08_mamba_ssm.py` (minor edit)

One `st.expander("→ Where next? Mamba-2 and the training efficiency problem")`:
- Two failure modes of Mamba-1 at scale
- One sentence on SSD duality
- `st.page_link` to page 09

---

## Files to create / modify

| File | Action | Notes |
|------|--------|-------|
| `Mamba_arc_critique.md` | CREATE | Prose critique + arc narrative |
| `core/scratch_ssm.py` | EXTEND | Append 6 new math functions |
| `viz/ssm_viz.py` | EXTEND | Append 9 new figure functions |
| `core/pretrained.py` | EXTEND | Optional `load_mamba1()` with try/except |
| `pages/09_mamba2_ssd.py` | CREATE | 5-section Mamba-2 page |
| `pages/10_mamba3.py` | CREATE | 5-section Mamba-3 page |
| `pages/08_mamba_ssm.py` | MINOR EDIT | Add bridge expander at bottom |
| `requirements.txt` | NO CHANGE | mamba-130m documented as optional in-page |

---

## Verification checklist

1. `streamlit run app.py` — pages 08, 09, 10 load without error
2. Page 09: SSD vs. attention overlay max error < 1e-4; histogram renders with or without mamba-130m
3. Page 10: parity task — Mamba-2 trajectory stays on real axis; Mamba-3 circles unit disk
4. Read 06 → 08 → 09 → 10 — each page opens with backward reference, closes with forward pointer
5. Disconnect test: open page 09 directly — intro should be self-sufficient without pages 01–07

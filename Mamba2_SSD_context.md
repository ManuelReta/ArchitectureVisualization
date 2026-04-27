# Mamba-2 / SSD Model Context

**Paper**: "Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality"  
**Authors**: Tri Dao & Albert Gu (2024) — arXiv:2405.21060

---

## 1. One-line identity

Mamba-2 is a selective state space model whose core layer (SSD) is simultaneously a linear-recurrence SSM and a form of masked kernel attention, connected through **semiseparable matrices**; this duality enables 2–8× faster training than Mamba-1 while matching Transformer perplexity.

---

## 2. Key equations

### Standard (LTI) SSM — Eq (1)
```math
h_t = A h_{t-1} + B x_t \qquad (1a)
y_t = C^\top h_t \qquad\qquad (1b)
```
where $A \in \mathbb{R}^{N \times N}$, $B,C \in \mathbb{R}^{N \times 1}$.

### Selective SSM (time-varying) — Eq (2)
```math
h_t = A_t h_{t-1} + B_t x_t \qquad (2a)
y_t = C_t^\top h_t \qquad\qquad\quad (2b)
```
Parameters $A_t, B_t, C_t$ depend on the input at each step.

### SSM matrix (sequentially semiseparable) form — Eq (3)
```math
y_t = \sum_{s=0}^{t} C_t^\top A_t \cdots A_{s+1} B_s \, x_s
\qquad
M_{ji} := C_j^\top A_j \cdots A_{i+1} B_i
```
The full pass is $y = Mx$ where $M$ is an $N$-semiseparable matrix.

### SSS representation — Eq (4)
```math
M_{ji} = C_j^\top A_j \cdots A_{i+1} B_i
```
$M = \mathrm{SSS}(A_{0:T}, B_{0:T}, C_{0:T})$

### 1-semiseparable (scalar) matrix — Eq (6)
```math
M = \mathrm{1SS}(a_{0:T}) :=
\begin{bmatrix}
1 & & & \\
a_1 & 1 & & \\
a_2 a_1 & a_2 & 1 & \\
\vdots & & & \ddots
\end{bmatrix}
```

### Scalar SSM recurrence — Eq (7)
```math
y_t = a_t y_{t-1} + x_t
```

### SSD scalar-identity specialization (quadratic dual) — Section 5.1
When $A_t = a_t I$ (scalar times identity):
```math
L := \mathrm{1SS}(a), \quad M = L \circ (CB^\top)
\quad\Rightarrow\quad
Y = (L \circ QK^\top) \cdot V
```
where $Q \leftrightarrow C$, $K \leftrightarrow B$, $V \leftrightarrow X$, and
```math
L_{ij} = \begin{cases} a_i \times \cdots \times a_{j+1} & i \ge j \\ 0 & i < j \end{cases}
```

### Masked kernel attention — Eq (10), (13)
```math
Y = (L \circ QK^\top) \cdot V
```
Computed as:
```math
G = QK^\top \quad (T,T)
\quad M' = G \circ L \quad (T,T)
\quad Y = M'V \quad (T,P)
```

### Linear attention (SMA linear mode) — Eq (15)
```math
Z = \mathrm{contract}(SP, SN \to SPN)(V, K) \qquad (15a)
H = \mathrm{contract}(TS, SPN \to TPN)(L, Z) \qquad (15b)
Y = \mathrm{contract}(TN, TPN \to TP)(Q, H) \qquad (15c)
```
Step (15b) is the bottleneck; when $L$ is a 1-SS matrix this is a scalar SSM scan.

### SSD block decomposition — Section 6
For block size $Q$, the semiseparable matrix $M$ splits into:
- **Diagonal blocks** $M^{(j,j)}$: intra-chunk SSM (computed via quadratic attention mode)
- **Off-diagonal blocks** $M^{(j,i)}$: low-rank via $C$-block-factors $\cdot$ $A$-block-factors $\cdot$ $B$-block-factors

### segsum helper (log-space)
```math
\mathrm{segsum}(x)_{ij} = \sum_{k=j+1}^{i} x_k \quad (i \ge j), \quad -\infty \text{ otherwise}
```
Then $\exp(\mathrm{segsum}(A))$ produces the 1-SS matrix $L$.

---

## 3. Algorithm pseudocode

### SSD Forward Pass (Listing 1 from paper)

```python
def segsum(x):
    # x: (..., T)  →  out: (..., T, T)  lower-triangular segment sums
    T = x.size(-1)
    x_cumsum = torch.cumsum(x, dim=-1)                       # (..., T)
    x_segsum = x_cumsum[..., :, None] - x_cumsum[..., None, :]  # (..., T, T)
    mask = torch.tril(torch.ones(T, T, dtype=bool), diagonal=0)
    x_segsum = x_segsum.masked_fill(~mask, -torch.inf)
    return x_segsum                                           # (..., T, T)

def ssd(X, A, B, C, block_len=64, initial_states=None):
    """
    X: (batch, length, n_heads, d_head)   – values / input sequence
    A: (batch, length, n_heads)            – log-decay scalars
    B: (batch, length, n_heads, d_state)  – expansion (keys)
    C: (batch, length, n_heads, d_state)  – contraction (queries)
    Returns:
      Y:           (batch, length, n_heads, d_head)
      final_state: (batch, n_heads, d_head, d_state)
    """
    assert X.shape[1] % block_len == 0
    n_chunks = X.shape[1] // block_len

    # Rearrange into chunks
    # X,B,C: (batch, n_chunks, block_len, n_heads, d_*)
    # A:     (batch, n_heads, n_chunks, block_len)
    X, A, B, C = [rearrange(x, "b (c l) ... -> b c l ...", l=block_len)
                  for x in (X, A, B, C)]
    A = rearrange(A, "b c l h -> b h c l")
    A_cumsum = torch.cumsum(A, dim=-1)   # (batch, n_heads, n_chunks, block_len)

    # ── Step 1: Diagonal blocks (intra-chunk, quadratic SMA mode) ──────────
    # L: (batch, n_heads, n_chunks, block_len, block_len)  — 1-SS mask per chunk
    L = torch.exp(segsum(A))
    # Y_diag: (batch, n_chunks, block_len, n_heads, d_head)
    Y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", C, B, L, X)

    # ── Step 2: Right factors — final state per chunk (B-block-factors) ─────
    # decay_states: (batch, n_heads, n_chunks, block_len)
    decay_states = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum)
    # states: (batch, n_chunks, n_heads, d_head, d_state)
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", B, decay_states, X)

    # ── Step 3: Center factors — inter-chunk SSM scan (A-block-factors) ─────
    if initial_states is None:
        initial_states = torch.zeros_like(states[:, :1])
    states = torch.cat([initial_states, states], dim=1)  # prepend h_0
    # decay_chunk: (batch, n_heads, n_chunks+1, n_chunks+1)
    decay_chunk = torch.exp(segsum(F.pad(A_cumsum[:, :, :, -1], (1, 0))))
    # new_states: (batch, n_chunks+1, n_heads, d_head, d_state)
    new_states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)
    states, final_state = new_states[:, :-1], new_states[:, -1]

    # ── Step 4: Left factors — state-to-output per chunk (C-block-factors) ──
    state_decay_out = torch.exp(A_cumsum)  # (batch, n_heads, n_chunks, block_len)
    # Y_off: (batch, n_chunks, block_len, n_heads, d_head)
    Y_off = torch.einsum("bclhn,bchpn,bhcl->bclhp", C, states, state_decay_out)

    # ── Combine diagonal + off-diagonal ─────────────────────────────────────
    Y = rearrange(Y_diag + Y_off, "b c l h p -> b (c l) h p")
    return Y, final_state
```

### Pure recurrent (autoregressive inference) mode
```python
def ssd_recurrent_step(h, x_t, a_t, b_t, c_t):
    """
    h:   (batch, n_heads, d_head, d_state)  – running state
    x_t: (batch, n_heads, d_head)
    a_t: (batch, n_heads)                   – scalar decay
    b_t: (batch, n_heads, d_state)
    c_t: (batch, n_heads, d_state)
    """
    # h_new = a_t * h + b_t ⊗ x_t
    h = a_t[:, :, None, None] * h + torch.einsum("bhn,bhp->bhpn", b_t, x_t)
    # y_t = C^T h
    y_t = torch.einsum("bhn,bhpn->bhp", c_t, h)
    return y_t, h
```

---

## 4. Parameter table

| Name | Shape | Description | Init note |
|------|-------|-------------|-----------|
| `W_x` | `(d_model, expand * d_model)` | Input projection for X (values) | std linear |
| `W_z` | `(d_model, expand * d_model)` | Gate branch projection | std linear |
| `W_B` | `(d_model, n_heads * d_state)` | Projection for B (keys) — shared across X heads | std linear |
| `W_C` | `(d_model, n_heads * d_state)` | Projection for C (queries) — shared across X heads | std linear |
| `W_A` | `(d_model, n_heads)` | Projection for log-decay scalars A | init to small negative values |
| `conv1d` | `(expand*d_model, 1, d_conv)` | Depthwise conv on X branch | std |
| `W_o` | `(expand * d_model, d_model)` | Output projection | std linear |
| `norm` | `(expand * d_model,)` | GroupNorm/RMSNorm before output proj | ones/zeros |

**Dimensions**: `d_state` = N (state expansion, e.g. 64–256); `d_head` = P (head dim, e.g. 64–128); `n_heads` = H = d_model / d_head; `expand` = 2 (typical).

**Head pattern (Multi-input SSM / MVA)**: B and C have shape `(T, 1, d_state)` — shared across H heads; X has shape `(T, H, d_head)`.

---

## 5. Key differences from prior models

- **Scalar-identity A structure**: Mamba-1 uses a diagonal $A_t \in \mathbb{R}^{N \times N}$; SSD restricts to $A_t = a_t I$ (a single scalar per head per timestep). This trades a small amount of expressivity for the ability to factor $M = L \circ (CB^\top)$, making the quadratic form look exactly like masked attention and enabling matmul-based kernels.

- **Larger head dimension P**: Mamba-1 uses $P=1$ (each channel independent). Mamba-2 uses $P \in \{64, 128\}$, analogous to Transformer head dims, so diagonal/off-diagonal block computations become dense matrix multiplications — critical for GPU tensor-core utilisation.

- **Parallel (not sequential) projections**: A, B, C, X are all projected from the block input simultaneously (like Q, K, V in attention), rather than having B, C be functions of X. This halves tensor-parallelism communication from 2 all-reduces to 1.

- **Block-decomposed forward pass**: Instead of a pure scan (Mamba-1) or pure attention, the SSD algorithm chunks the sequence, computes diagonal blocks via the quadratic form (parallel, uses matmul) and stitches off-diagonal blocks via a short scalar scan over chunk states — getting $O(TN^2)$ FLOPs and $O(TN)$ memory with full hardware efficiency.

- **Extra normalization layer**: GroupNorm/RMSNorm inserted before the output projection. Improves training stability at scale and is compatible with tensor-parallel GroupNorm (number of groups divisible by TP degree).

- **Multi-value attention (MVA) head pattern**: B and C shared across X heads (vs. multi-head where all are independent). Empirically outperforms MQA/MKA by a large margin for the same total state size.

---

## 6. Failure modes / limitations

- **Finite state bottleneck**: All history is compressed into an $N^2$-dimensional state. Tasks requiring exact retrieval of many key-value pairs (e.g. phonebook lookup, hard MQAR) are challenging; Mamba-1 nearly fails MQAR while Mamba-2 (N=256) recovers, but still requires large N.

- **Does not generalise softmax attention**: SSD cannot approximate arbitrary attention kernels that lack a finite feature map. In-context copying tasks where exact position lookup is needed are harder for SSD than for full attention.

- **Scalar A expressivity loss**: Restricting $A_t$ from diagonal (Mamba-1) to scalar-times-identity loses some per-channel temporal dynamics. The authors note this is a deliberate efficiency trade-off; more general diagonal $A_t$ would require non-attention-like quadratic forms and loses hardware efficiency.

- **Short-sequence regime**: At sequence length ≤ 2K, FlashAttention-2 is faster than SSD; the crossover is ~2K tokens. A pure Transformer with L layers also has L/2 efficient MLP layers, so a Mamba-2 stack can be slower per-parameter at short sequences.

- **Non-causal usage**: The semiseparable structure is defined for the lower-triangular (causal) case. Non-causal/bidirectional extensions require additional design work.

---

## 7. Visualization-worthy moments

1. **Semiseparable matrix M** `(T, T)` — Plot the full $T \times T$ matrix with colour coding. Lower-triangular rank-N structure is visible: every sub-block on/below diagonal has rank ≤ N. *Insight*: shows why SSMs can be written as a single matrix multiply and how information decays with distance.

2. **1-SS mask L** `(T, T)` — Visualise $L_{ij} = \prod_{k=j+1}^{i} a_k$ as a heatmap alongside the standard causal mask and the RetNet decay mask. *Insight*: the input-dependent exponential decay is how the model positions its "attention" without positional embeddings.

3. **Block decomposition of M** — Highlight diagonal blocks (intra-chunk) vs. shaded off-diagonal rank-1 low-rank blocks. *Insight*: communicates the core algorithmic idea that the SSD algorithm exploits.

4. **Hidden states H** `(T/Q, d_head, d_state)` — the chunk-boundary states that are passed between chunks. *Insight*: visualises the fixed-size memory the model uses; contrast with attention's growing KV-cache.

5. **A cumulative sum / decay profile** `(n_heads, T)` — plot $\exp(\sum_{k} a_k)$ over time for several heads. *Insight*: some heads learn to integrate over long contexts (slow decay), others focus locally (fast decay) — analogous to attention head diversity.

6. **SSD vs. softmax attention matrix** side-by-side — both of shape `(T, T)`. Softmax is normalised row-wise; SSD matrix is the element-wise product $L \circ CB^\top$. *Insight*: makes the "SSD ≈ attention without softmax" claim concrete and measurable.

7. **Gram matrix G = CB^T** `(T, T)` — before and after multiplying by L. *Insight*: shows the two components of the SSD quadratic form: the kernel features ($CB^\top$) and the positional gating ($L$).

8. **Multihead pattern comparison** — bar chart of perplexity for MVA / MQA / MKA / MHA at the same total state size. *Insight*: demonstrates that *which* projection is shared (B,C vs. X) matters fundamentally despite identical parameter counts.

---

## 8. Notation glossary

| Symbol | Meaning | Typical shape |
|--------|---------|---------------|
| $T$ | Sequence (time) length | scalar |
| $N$ | State/feature dimension (`d_state`) | 64–256 |
| $P$ | Head dimension (`d_head`) | 64–128 |
| $H$ | Number of heads (`n_heads`) | D/P |
| $D$ | Model dimension (`d_model`) | 768–2560 |
| $A_t$ | Recurrent (state) matrix at step $t$ | $(N,N)$ or scalar |
| $a_t$ | Scalar decay (SSD: $A_t = a_t I$) | scalar per head |
| $B_t$ | Input expansion matrix | $(N,1)$ or $(N,P)$ |
| $C_t$ | Output contraction matrix | $(N,1)$ or $(N,P)$ |
| $X$ | Input sequence (values $V$) | $(T,P)$ |
| $Y$ | Output sequence | $(T,P)$ |
| $h_t$ | Hidden state | $(N,P)$ |
| $M$ | Semiseparable sequence transformation matrix | $(T,T)$ |
| $L$ | 1-semiseparable structured mask | $(T,T)$ lower-tri |
| $Q,K,V$ | Attention queries/keys/values | $(T,N)$, $(T,N)$, $(T,P)$ |
| $G$ | Gram matrix $QK^\top$ (or $CB^\top$) | $(T,T)$ |
| $Q$ (block size) | Chunk length in SSD algorithm | scalar (e.g. 64) |
| $\mathrm{segsum}$ | Segment sum: $\mathrm{segsum}(x)_{ij} = \sum_{k=j+1}^i x_k$ | $(T,T)$ |
| $\circ$ | Hadamard (elementwise) product | — |

---

## 9. Empirical results summary

**Where it wins**: On Chinchilla scaling laws (125M–1.3B params, Pile), Mamba-2 Pareto-dominates both Mamba-1 and Transformer++ in perplexity vs. wall-clock time; a 2.7B Mamba-2 model scores 60.2 average on zero-shot benchmarks, matching or beating Pythia-6.9B. The SSD kernel is 2–8× faster than Mamba-1's fused scan and faster than FlashAttention-2 at sequence lengths ≥ 2K.

**Where it is competitive**: On standard downstream tasks (LAMBADA, HellaSwag, PIQA, ARC, WinoGrande) Mamba-2 is roughly on par with Transformer++ at equal parameter count; adding 6 attention layers to 58 SSD layers (Mamba-2-Attention) further improves perplexity from 6.09 → 5.95 and average accuracy to 61.0.

**Where it underperforms**: Hard associative-recall (MQAR) with small state sizes (N=16) and long sequences (1024) still trails vanilla attention; Mamba-1 nearly collapses on this task. Copying tasks and tasks requiring exact token-level retrieval remain harder for recurrent models than for full attention due to finite state capacity.

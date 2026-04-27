# Mamba-3 Model Context

**Paper**: "Mamba-3: Improved Sequence Modeling using State Space Principles"  
**Authors**: Lahoti, Li, Chen, Wang, Bick, Kolter, Dao, Gu (2026) — arXiv:2603.15569

---

## 1. One-line identity

Mamba-3 is a sub-quadratic sequence model that improves Mamba-2 with three SSM-theoretic changes—exponential-trapezoidal discretization, complex-valued state transitions (implemented via data-dependent RoPE), and MIMO projections—advancing the quality/inference-efficiency Pareto frontier for language modeling.

---

## 2. Key equations

### Mamba-2 base recurrence — Eq (1)
```math
h_t = \alpha_t h_{t-1} + \gamma_t B_t x_t, \qquad y_t = C_t^\top h_t
```
where $\alpha_t \coloneqq e^{\Delta_t A_t} \in (0,1)$, $\gamma_t \coloneqq \Delta_t$.

### SSD parallel form — Eq (2)
```math
Y = (L \odot C B^\top) X
```
$L \in \mathbb{R}^{T \times T}$ is a structured mask; $B, C \in \mathbb{R}^{T \times N}$; $X \in \mathbb{R}^{T \times D}$.

### Mamba-2 mask — Eq (3)
```math
L = \begin{bmatrix} 1 \\ \alpha_1 & 1 \\ \vdots & & \ddots \\ \alpha_{T\cdots1} & \cdots & \alpha_T & 1 \end{bmatrix} \cdot \mathrm{Diag}(\gamma)
```

### Exponential-Trapezoidal recurrence — Proposition 1, Eq (5-6)
```math
h_t = e^{\Delta_t A_t} h_{t-1}
    + (1-\lambda_t)\Delta_t e^{\Delta_t A_t} B_{t-1} x_{t-1}
    + \lambda_t \Delta_t B_t x_t
```
Shorthand:
```math
h_t \coloneqq \alpha_t h_{t-1} + \beta_t B_{t-1} x_{t-1} + \gamma_t B_t x_t
```
where $\alpha_t = e^{\Delta_t A_t}$, $\beta_t = (1-\lambda_t)\Delta_t e^{\Delta_t A_t}$, $\gamma_t = \lambda_t \Delta_t$, and $\lambda_t \in [0,1]$ is a data-dependent scalar (default: $\lambda_t = \sigma(u_t)$).  
Setting $\lambda_t = 1$ recovers Mamba-2 (Euler); $\lambda_t = 1/2$ gives the classical trapezoid rule.

### Mamba-3 SSD mask — Eq (7)
```math
L = \underbrace{\begin{bmatrix}1 \\ \alpha_1 & 1 \\ \alpha_2\alpha_1 & \alpha_2 & 1 \\ \vdots & & & \ddots \end{bmatrix}}_{\text{1-semisep.}} \cdot \underbrace{\begin{bmatrix} \gamma_0 \\ \beta_1 & \gamma_1 \\ 0 & \beta_2 & \gamma_2 \\ \vdots & & & \ddots \end{bmatrix}}_{\text{2-band}}
```
The 2-band factor encodes the convolution induced by the trapezoidal update on the state-input $B_t x_t$.

> **Mamba-2 special case**: setting $\beta_t = 0$ (i.e. $\lambda_t = 1$, Euler) collapses the 2-band matrix to `diag(γ)`, recovering the Mamba-2 mask exactly. Visualizing both masks side-by-side directly shows the one extra sub-diagonal stripe that Mamba-3 adds.

### Complex SSM (continuous) — Eq (8)
```math
\dot{h}(t) = \mathrm{Diag}\!\bigl(A(t)+i\theta(t)\bigr) h(t) + \bigl(B(t)+i\hat{B}(t)\bigr)x(t)
```
```math
y(t) = \mathrm{Re}\!\bigl((C(t)+i\hat{C}(t))^\top h(t)\bigr)
```

### Real-valued equivalent (block-diagonal rotation) — Eq (9)
```math
h_t = e^{\Delta_t A_t} R_t h_{t-1} + \Delta_t B_t x_t, \qquad y_t = C_t^\top h_t
```
where
```math
R_t \coloneqq \mathrm{Block}\!\bigl\{R(\Delta_t \theta_t[i])\bigr\}_{i=1}^{N/2}, \quad
R(\theta) \coloneqq \begin{bmatrix}\cos\theta & -\sin\theta \\ \sin\theta & \cos\theta\end{bmatrix}
```
```math
B_t \coloneqq \begin{bmatrix}B_t \\ \hat{B}_t\end{bmatrix}\in\mathbb{R}^N, \quad
C_t \coloneqq \begin{bmatrix}C_t \\ -\hat{C}_t\end{bmatrix}\in\mathbb{R}^N
```

### RoPE trick — Eq (10)
```math
h_t = e^{\Delta_t A_t} h_{t-1} + \Bigl(\prod_{i=0}^{t} R_i^\top\Bigr)\Delta_t B_t x_t, \quad
y_t = \Bigl[\Bigl(\prod_{i=0}^{t} R_i^\top\Bigr) C_t\Bigr]^\top h_t
```
The complex transition is absorbed into cumulative rotations applied to $B_t$ and $C_t$ (the SSM's K/Q), exactly like RoPE but data-dependent.

### Full Mamba-3 recurrence (trapezoidal + complex) — Proposition 4, Eq (11)
```math
h_t = \alpha_t h_{t-1}
    + \beta_t \Bigl(\prod_{i=0}^{t-1} R_i^\top\Bigr) B_{t-1} x_{t-1}
    + \gamma_t \Bigl(\prod_{i=0}^{t}\; R_i^\top\Bigr) B_t x_t
```
```math
y_t = \Bigl[\Bigl(\prod_{i=0}^{t} R_i^\top\Bigr) C_t\Bigr]^\top h_t
```

### MIMO recurrence — Eqs (12-14)
```math
h_t^{(j)} \leftarrow \alpha_t h_{t-1}^{(j)} + \Delta_t B_t^{(j)} x_t^{(j)} \quad j=0,\ldots,R-1
```
```math
h_t = \sum_{j=0}^{R-1} h_t^{(j)}
```
```math
y_t^{(i)} \leftarrow \bigl(C_t^{(i)}\bigr)^\top h_t
```

---

## 3. Algorithm pseudocode

### SISO forward pass (single sequence position $t$)

```python
def mamba3_siso_step(u_t, H_prev, state):
    # u_t: (D,)  — input token embedding
    # H_prev: (N, P)  — previous hidden state (N=state_size, P=head_dim)
    # Returns y_t: (P,) and updated H_t: (N, P)

    # 1. Linear projections
    x_t   = W_X  @ u_t          # (P,)       — SSM value input
    z_t   = W_Z  @ u_t          # (P,)       — SiLU gate
    B_t_r = W_Br @ u_t          # (N/2,)     — real part of B
    B_t_i = W_Bi @ u_t          # (N/2,)     — imag part of B
    C_t_r = W_Cr @ u_t          # (N/2,)
    C_t_i = W_Ci @ u_t          # (N/2,)
    A_t   = W_A  @ u_t          # (1,)       — log-space real decay
    theta  = W_th @ u_t         # (N/2,)     — rotation frequencies
    delta  = softplus(W_d @ u_t)# (1,)       — step size Δ_t
    lam    = sigmoid(W_lam @ u_t)# (1,)      — trapezoidal weight λ_t

    # 2. BC Normalization (QKNorm)
    B_t = rms_norm(concat(B_t_r, B_t_i))   # (N,)
    C_t = rms_norm(concat(C_t_r, -C_t_i))  # (N,)
    B_t = B_t + b_B_bias                   # learnable bias (N,)
    C_t = C_t + b_C_bias                   # learnable bias (N,)

    # 3. Trapezoidal scalars
    alpha = exp(delta * A_t)               # (1,)
    beta  = (1 - lam) * delta * alpha      # (1,)
    gamma = lam * delta                    # (1,)

    # 4. Rotation matrix R_t (block-diagonal, 2x2 blocks)
    angles = delta * theta                 # (N/2,)
    # cumulative product via state variable
    phi = state['cumulative_phase'] + angles  # (N/2,)  tracked per head
    cos_phi, sin_phi = cos(phi), sin(phi)

    def rotate(v):
        # v: (N,) = concat(v_r, v_i) of shape (N/2,) each
        v_r, v_i = v[:N//2], v[N//2:]
        return concat(cos_phi*v_r - sin_phi*v_i,
                      sin_phi*v_r + cos_phi*v_i)

    # 5. Apply cumulative RoPE to B (current and prev) and C
    B_rot_curr = rotate(B_t)               # (N,)
    B_rot_prev = state['B_rot_prev']       # (N,) stored from t-1
    C_rot      = rotate(C_t)               # (N,)

    # 6. Trapezoidal state update  H: (N, P)
    H_t = (alpha * H_prev
           + outer(beta  * B_rot_prev, state['x_prev'])   # (N,P)
           + outer(gamma * B_rot_curr, x_t))               # (N,P)

    # 7. Output
    y_t = C_rot @ H_t                      # (P,)
    y_t = y_t * silu(z_t)                  # gating

    # 8. Output projection
    out = W_O @ y_t                        # (D,)

    state.update({'cumulative_phase': phi,
                  'B_rot_prev': B_rot_curr,
                  'x_prev': x_t})
    return out, H_t
```

### MIMO forward pass (rank-R extension, decode step)

```python
def mamba3_mimo_step(u_t, H_prev, state, R=4):
    # H_prev: (N, P) — shared state matrix

    # Projections — B, C expanded by rank R
    B_t = rms_norm(W_B @ u_t) + b_B  # (N, R)
    C_t = rms_norm(W_C @ u_t) + b_C  # (N, R)

    x_raw = W_Xp @ u_t               # (P,)
    X_t   = outer(x_raw, W_Xs)       # (P, R)  element-wise scale by learned vector
    Z_t   = outer(W_Zp @ u_t, W_Zs) # (P, R)

    # Scalars same as SISO
    alpha, beta, gamma = compute_scalars(u_t)
    B_rot_curr, B_rot_prev, C_rot = apply_rope(B_t, C_t, state)

    # MIMO state update: matmul instead of outer product
    H_t = (alpha * H_prev
           + beta  * B_rot_prev @ X_prev.T   # (N, P)
           + gamma * B_rot_curr @ X_t.T)     # (N, P)

    Y_t = H_t.T @ C_rot                      # (P, R)
    Y_t = Y_t * silu(Z_t)                    # (P, R)

    # Down-project
    out = W_O @ (W_Op @ Y_t.reshape(-1))     # (D,)
    return out, H_t
```

### Parallel (training) forward — chunked SSD
```python
# For training, use the SSD chunked algorithm.
# The Mamba-3 mask L is 1-semisep ⊗ 2-band (Eq 7).
# Step 1: Apply cumulative RoPE to B_{0:T} and C_{0:T}   (T, N)
# Step 2: Compute trapezoidal β, γ weights                (T,)
# Step 3: Form V = concat(γ*B_rot_curr, β*B_rot_prev)     implicit 2-band conv
# Step 4: Run SSD intra-chunk quadratic + inter-chunk recurrent
# Step 5: Contract with C_rot to get Y                    (T, D)
```

---

## 4. Parameter table

| Name | Shape | Description | Init |
|------|-------|-------------|------|
| `W_B` | `(D, N[, R])` | Input-to-B projection | standard |
| `W_C` | `(D, N[, R])` | Input-to-C projection | standard |
| `W_A` | `(D, 1)` | Real log-decay projection | standard |
| `W_theta` | `(D, N/2)` | Imaginary rotation frequency projection | standard |
| `W_delta` | `(D, 1)` | Step-size projection (softplus activated) | standard |
| `W_lambda` | `(D, 1)` | Trapezoidal weight projection (sigmoid activated) | standard |
| `W_X` | `(D, P)` | SSM value-input projection (SISO) | standard |
| `W_Z` | `(D, P)` | Gate projection | standard |
| `W_O` | `(P, D)` | Output projection | standard |
| `b_B` | `(N[, R])` | Learnable B bias (head-specific, channel-wise) | ones |
| `b_C` | `(N[, R])` | Learnable C bias (head-specific, channel-wise) | ones |
| `W_Xp` | `(D, P)` | MIMO: base X projection | standard |
| `W_Xs` | `(R,)` | MIMO: per-rank scale for X | standard |
| `W_Op` | `(P*R, P)` | MIMO: down-project rank dim | standard |

Typical values (1.5B model): $D=2048$, $N=128$, $P=64$, $R=4$ (MIMO), heads$=32$.

---

## 5. Key differences from prior models

- **Exponential-trapezoidal vs. exponential-Euler (Mamba-2, Eq 6 vs old Eq 1)**: Mamba-3 replaces the single-term state-input $\gamma_t B_t x_t$ with a two-term blend of current *and* previous inputs weighted by $\lambda_t$. This induces an implicit width-2 convolution on the state-input $B_t x_t$ *inside* the recurrence (not an independent conv layer), making the external short causal convolution of Mamba-2 redundant.

- **Complex-valued state via data-dependent RoPE (Eq 9-11)**: Mamba-2 restricts eigenvalues to real non-negative values, preventing "rotational" hidden-state dynamics and failing parity/state-tracking tasks. Mamba-3 uses complex eigenvalues, implemented as block-diagonal 2×2 rotation matrices on the hidden state. Via the RoPE trick, this reduces to applying cumulative data-dependent rotations to $B_t$ and $C_t$—lightweight and compatible with existing SSD training kernels.

- **MIMO instead of SISO outer-product (Eq 12-14)**: Mamba-2's state update $h_t \leftarrow \alpha_t h_{t-1} + B_t x_t^\top$ is a rank-1 outer product, giving arithmetic intensity ≈2.5 ops/byte (memory-bound). MIMO generalizes $B_t \in \mathbb{R}^{N \times R}$, $x_t \in \mathbb{R}^{P \times R}$, turning the outer product into a matmul that utilizes tensor cores and scales arithmetic intensity by $R$ at fixed state size.

- **BC normalization (QKNorm) replaces post-gate RMSNorm**: RMSNorm after $B$/$C$ projections (mirroring QKNorm in Transformers) stabilizes large-scale training and removes the need for the post-gate RMSNorm from Mamba-2 in pure SSM models.

- **Learnable $B$, $C$ biases**: Data-independent bias terms added after BCNorm synergize with trapezoidal discretization to introduce convolution-like behavior, empirically replacing the need for the stand-alone short causal convolution present in Mamba-2.

- **Removal of external short convolution (Mamba-1/-2 feature)**: Both Mamba-1 and Mamba-2 include a depthwise causal 1-D convolution (width ~4) before the SSM input. In Mamba-3 the β-term of the trapezoidal update *internally* carries $B_{t-1}x_{t-1}$ into the recurrence, and the B/C biases add a static mixing component — together equivalent to a data-dependent width-2 conv inside the SSM. Ablations (Table 5a) confirm that adding back an external conv gives no improvement (ppl 15.85 vs 15.72 baseline), making the component redundant and simplifying the block.

---

## 6. Failure modes / limitations

- **Semi-structured information extraction**: On SWDE (48.8→28.5) and FDA (58.4→23.4), pure Mamba-3 substantially underperforms the Transformer (Table 4). Fixed-size state cannot re-attend to structured tokens scattered across long documents.

- **State tracking with brackets**: Mamba-3 achieves 87.75% on Modular Arithmetic *with* brackets vs. 93.50% for GDN (Table 5b)—the complex state partially but not fully closes the gap for nested compositional tasks.

- **Out-of-distribution retrieval without hybrid architecture**: Pure Mamba-3 SISO NIAH-Single-3 at 4096 tokens scores only 34.2; adding even a few self-attention layers (hybrid 5:1 ratio) raises this dramatically.

- **Prefill overhead for MIMO**: MIMO incurs ~20% prefill latency increase vs SISO due to the extra matmul rank (Table 7); this matters in batch-serving scenarios.

- **Theoretical error rate caveat**: The $O(\Delta_t^3)$ error of exponential-trapezoidal only holds when $\lambda_t = \frac{1}{2} + O(\Delta_t)$; the empirically best parameterization $\lambda_t = \sigma(u_t)$ does *not* enforce this (Remark 3 / Section A.3).

---

## 7. Visualization-worthy moments

1. **$\lambda_t$ gate values** `(T,)` — A heatmap of $\lambda_t = \sigma(u_t)$ over sequence positions. Values near 1 collapse to Mamba-2 (Euler); values near 0 weight the *previous* input heavily. Reveals where the model behaves like a width-2 convolution vs. a point-update.

2. **State-transition decay $\alpha_t$** `(T,)` — Plot $\alpha_t = e^{\Delta_t A_t}$ over tokens. Near 1 means long memory; near 0 means forget. Contrast with attention's uniform look-back to show selective memory.

3. **Cumulative rotation phase $\phi_t = \sum_{i=0}^{t} \Delta_i \theta[j]$** `(T, N/2)` — Heatmap per frequency channel. Analogous to the sinusoidal PE plot in transformers, but data-dependent. Shows how different channels oscillate at different rates driven by the input.

4. **Rotated vs. unrotated $B_t$** `(T, N)` — Side-by-side heatmaps of $B_t$ before and after applying cumulative RoPE. Illustrates how positional information is encoded in the key-like projection without an explicit PE table.

5. **Trapezoidal two-term state-input** `(T, N)` — Compare $\gamma_t B_t x_t$ (current, as in Mamba-2) vs. $\beta_t B_{t-1} x_{t-1}$ (previous). The ratio $\beta/\gamma$ shows which positions rely on the carry-over term—often at boundaries and rare tokens.

6. **Hidden state matrix $H_t$** `(N, P)` — Visualize as a 2-D heatmap at successive time steps. Demonstrates how the fixed-size state compresses context—rank-1 updates (SISO) leave low-rank structure; MIMO updates (rank $R$) partially fill more of the state.

7. **MIMO vs. SISO state updates** `(N, P)` — Animate the outer-product rank-1 update of SISO against the matmul rank-$R$ update of MIMO for the same token. Builds intuition for why MIMO achieves higher arithmetic intensity without expanding state size.

8. **Parity task hidden state trajectory** `(T, 2)` — For a bit sequence, reduce $H_t$ to 2-D (one rotation pair) and plot the trajectory. Should rotate by $\pi$ on each "1" bit. Contrast with Mamba-2 (real eigenvalue, cannot represent this rotation) vs. Mamba-3 (complex, circular trajectory).

9. **SSD mask L: Mamba-2 vs Mamba-3 side-by-side** `(T, T)` each — Plot both structured masks at the same scale. Mamba-2's mask has a single diagonal band of $\gamma_t$ values; Mamba-3's mask has an *additional sub-diagonal stripe* of $\beta_t$ values. The visual difference is minimal (one extra stripe) yet responsible for the implicit conv that replaces the external depthwise conv. Connects directly to `Mamba2_SSD_context.md` Section 7 item 1 (the semiseparable matrix $M$).

10. **Eigenvalue locus on the complex plane** `(N/2,)` per step — Scatter plot of $\alpha_t e^{i\Delta_t\theta[j]}$ for all frequency channels $j$. Mamba-2 points cluster on the positive real segment $[0,1]$; Mamba-3 points distribute around the interior of the unit disk. Animate across $T$ to show that inputs drive the phase: a "1" bit in a parity task moves every point by $\approx \pi$ in the imaginary direction. This is the single clearest visualization of *why* real eigenvalues cannot track parity.

11. **Trapezoidal vs Euler per-step approximation error** `(T,)` — For the same sequence, compute $\lVert h_t^{\text{trap}} - h_t^{\text{Euler}} \rVert / \lVert h_t \rVert$ at each position. Peaks at token boundaries and high-frequency input changes. Overlays naturally with the $\lambda_t$ curve (viz moment 1): where $\lambda_t \approx 1$ the error collapses to zero, confirming the model adaptively degrades to Mamba-2 where the extra term adds no value.

12. **Perplexity vs relative state size (Pareto frontier)** — Re-plot Figure 3: three curves (Mamba-2, Mamba-3 SISO, Mamba-3 MIMO) over $d_{\text{state}} \in \{16,32,64,128\}$. Mamba-3's curve lies below and to the left of Mamba-2 at every point. Annotate the cross-over: Mamba-3 with $d_{\text{state}}=64$ beats Mamba-2 with $d_{\text{state}}=128$ in perplexity while being 2× faster at decode. This is the primary efficiency argument and pairs well with the LSTM comparison table from `06_lstm_baseline.py`.

---

## 8. Notation glossary

| Symbol | Meaning | Typical shape |
|--------|---------|---------------|
| $T$ | Sequence length | scalar |
| $D$ | Model dimension | scalar (2048 for 1.5B) |
| $N$ | SSM state size | scalar (128) |
| $P$ | Head dimension | scalar (64) |
| $R$ | MIMO rank | scalar (4) |
| $h_t$ | Hidden state (real equivalent) | $(N,)$ or $(N,P)$ |
| $x_t$ | SSM scalar (SISO) or vector (MIMO) input | $(P,)$ or $(P,R)$ |
| $B_t$ | Input projection (after BCNorm + bias) | $(N,)$ or $(N,R)$ |
| $C_t$ | Output projection (after BCNorm + bias) | $(N,)$ or $(N,R)$ |
| $A_t$ | Real log-decay (scalar) | scalar |
| $\theta_t$ | Rotation frequencies (imaginary decay) | $(N/2,)$ |
| $\Delta_t$ | Step size | scalar |
| $\lambda_t$ | Trapezoidal interpolation weight | scalar $\in[0,1]$ |
| $\alpha_t$ | Discrete state transition $e^{\Delta_t A_t}$ | scalar |
| $\beta_t$ | Trapezoidal coefficient for $t-1$ term | scalar |
| $\gamma_t$ | Trapezoidal coefficient for $t$ term | scalar |
| $R_t$ | Block-diagonal rotation matrix | $(N, N)$ |
| $L$ | SSD structured mask | $(T, T)$ |
| $\odot$ | Hadamard (element-wise) product | — |

---

## 9. Empirical results summary

At the 1.5B scale, Mamba-3 SISO improves average downstream accuracy by +0.6 pp over the next best linear model (GDN) and Mamba-3 MIMO adds a further +1.2 pp for a total +1.8 pp over GDN, while Mamba-3 achieves comparable perplexity to Mamba-2 using only **half the state size** (Table 3, Figure 3). On state-tracking synthetics, Mamba-3 scores 100% on Parity and 98.51% on Modular Arithmetic (no brackets) where Mamba-2 scores <1% and <48% respectively (Table 5b). However, on semi-structured extraction tasks (SWDE, FDA), pure Mamba-3 still trails the Transformer by 20–35 points absolute, confirming that fixed-state linear models require hybrid attention layers for strong in-context retrieval.

---

## 10. Mamba-1 → Mamba-2 → Mamba-3 lineage

*Use this table when building a comparison UI or connecting pages across the visualizer.*

| Feature | Mamba-1 | Mamba-2 (SSD) | Mamba-3 |
|---------|---------|----------------|----------|
| **A matrix** | Diagonal real $(N,N)$/channel | Scalar $a_t I$, real (1 value/head) | Same + imaginary $\theta_t I$ → complex via RoPE trick |
| **Discretization** | Exponential-Euler (heuristic ZOH) | Exponential-Euler | Exponential-Trapezoidal ($\lambda_t$-weighted 2-term) |
| **State-input terms** | 1: $\gamma_t B_t x_t$ | 1: $\gamma_t B_t x_t$ | 2: $\beta_t B_{t-1}x_{t-1} + \gamma_t B_t x_t$ |
| **External short conv** | Yes (depthwise width ~4) | Yes (depthwise width ~4) | **Removed** (implicit via β-term + B/C biases) |
| **Head dimension P** | 1 (pure SISO per channel) | 64–128 (multi-value / matmul) | 64–128; optionally MIMO rank $R$ |
| **B/C normalization** | None | Post-gate RMSNorm (stability) | **QKNorm on B/C** (BCNorm); post-gate optional |
| **B/C learned biases** | No | No | Yes — head-specific, channel-wise, init ones |
| **MIMO** | No ($R=1$ implicit) | No ($R=1$ implicit) | Optional $R=4$; outer-product→matmul at decode |
| **Eigenvalue type** | Real non-negative | Real non-negative | **Complex** (unit-disk rotation) |
| **State tracking** | Fails parity | Fails parity | Solves parity 100% |
| **SSD mask $L$** | N/A (parallel scan) | `diag(γ) × lower-tri(α)` | `2-band(β,γ) × lower-tri(α)` |
| **Training kernel** | Parallel selective scan | Chunked SSD matmul | Same +  extended 2-band mask; MIMO chunk size $C/R$ |
| **arXiv** | 2312.00752 | 2405.21060 | 2603.15569 |

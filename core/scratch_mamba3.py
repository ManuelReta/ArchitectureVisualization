"""
Mamba-3 math operations.

Implements three orthogonal additions over Mamba-2 / SSD:
  1. Complex eigenvalues via data-dependent RoPE       (parity / oscillation tasks)
  2. Exponential-trapezoidal discretization           (implicit width-2 conv, removes external conv)
  3. MIMO rank-R state update                         (GPU arithmetic intensity scaling)

All functions return dicts of intermediate tensors for page-level inspection.

Reference: "Mamba-3: Improved Sequence Modeling using State Space Principles"
           Lahoti, Li, Chen, Wang, Bick, Kolter, Dao, Gu (2026) — arXiv:2603.15569
"""

import math
import torch
import torch.nn.functional as F
from typing import List, Tuple


# ═══════════════════════════════════════════════════════════════════════════
# Parity task — the motivating failure demo
# ═══════════════════════════════════════════════════════════════════════════

def parity_sequence(bits: List[int]) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Convert a binary sequence to an SSM input signal and running-parity target.

    Input signal :  +1.0 for bit=1   (strong signal)
                    -0.1 for bit=0   (near-zero noise)
    Parity target:  +1.0 if the cumulative XOR so far is 1
                    -1.0 if the cumulative XOR so far is 0

    The asymmetric encoding (+1 vs -0.1) means only '1' bits drive significant
    state updates — near-zero inputs produce near-zero B_t and γ_t terms.

    Args:
        bits : list[int]  — 0 or 1 for each position

    Returns:
        x       : (L,)  input signal
        targets : (L,)  running parity labels as {+1, -1}
    """
    x = torch.tensor([1.0 if b else -0.1 for b in bits])
    parity = 0
    labels = []
    for b in bits:
        parity ^= b
        labels.append(1.0 if parity else -1.0)
    return x, torch.tensor(labels, dtype=torch.float32)


# ═══════════════════════════════════════════════════════════════════════════
# Mamba-2 real recurrence on parity task
# ═══════════════════════════════════════════════════════════════════════════

def mamba2_real_recurrence(
    x: torch.Tensor,   # (L,) input signal from parity_sequence
    N: int = 4,
    seed: int = 42,
) -> dict:
    """
    Simplified Mamba-2 real-eigenvalue SSM on the parity task.

    A_t = exp(Δ_t · A_log)  where A_log < 0,  so A_t ∈ (0, 1) always.

    Because A_t is always POSITIVE, h_t can only decay toward zero — it can
    never flip sign based on the A matrix alone.  The input term B·x_t can
    push h in either direction, but without a rotation mechanism the state
    cannot reliably track sign alternations.

    Args:
        x    : (L,) from parity_sequence  (+1 = bit-1,  -0.1 = bit-0)
        N    : state dimension (first 2 dims are used for 2D trajectory)
        seed : reproducibility

    Returns dict:
        hidden_states : (L, N)
        outputs       : (L,)   y_t = C · h_t (attempts to track parity)
        eigenvalues   : (L,)   a_t = exp(Δ_t · A_log) — all in (0, 1)
        inputs        : (L,)
    """
    rng = torch.Generator()
    rng.manual_seed(seed)

    L = len(x)
    A_log = torch.tensor(-1.0)                 # fixed; A_t = exp(Δ · (-1)) ∈ (0, 1)
    B = torch.randn(N, generator=rng) / math.sqrt(N)
    C = torch.zeros(N)
    C[0] = 1.0                                 # read output from first dimension

    hidden_states = torch.zeros(L, N)
    outputs       = torch.zeros(L)
    eigenvalues   = torch.zeros(L)
    h = torch.zeros(N)

    for t in range(L):
        delta_t = F.softplus(torch.tensor(x[t].item() + 0.5))
        a_t = torch.exp(delta_t * A_log).item()       # ∈ (0, 1) — real, positive
        h = a_t * h + B * x[t]                        # pure decay: cannot flip sign via A
        hidden_states[t] = h.detach()
        outputs[t]       = (C * h).sum()
        eigenvalues[t]   = a_t

    return {
        "hidden_states": hidden_states,
        "outputs":       outputs,
        "eigenvalues":   eigenvalues,
        "inputs":        x,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Mamba-3 complex recurrence via data-dependent RoPE
# ═══════════════════════════════════════════════════════════════════════════

def mamba3_complex_recurrence(
    x: torch.Tensor,               # (L,) input signal
    N: int = 4,                    # must be even
    theta_scale: float = math.pi,  # rotation angle per bit=1 token
    seed: int = 42,
) -> dict:
    """
    Mamba-3 complex recurrence via block-diagonal rotation (data-dependent RoPE).

    State transition each step:
        h_t = a_t · R(Δ_t · θ_t) · h_{t-1}  +  B · x_t

    R(φ) is a block-diagonal matrix of 2×2 rotations:
        R_pair(φ_j) = [[cos φ_j, −sin φ_j],
                       [sin φ_j,  cos φ_j]]

    θ_t is input-dependent:  θ_t = theta_scale · ReLU(x_t)
    So  '1' bits  → rotation by ≈ theta_scale  (e.g. π → flips sign)
        '0' bits  → rotation by ≈ 0            (state mostly preserved)

    For parity with theta_scale = π:
        Each '1' bit rotates the first state pair by π → h[0] flips sign → tracks parity ✓

    Args:
        x           : (L,) from parity_sequence or any input signal
        N           : state dimension (even — pairs form 2×2 rotation blocks)
        theta_scale : rotation angle per unit of positive input
        seed        : reproducibility

    Returns dict:
        hidden_states  : (L, N)
        outputs        : (L,)    y_t = C · h_t
        phi_seq        : (L, N//2)  cumulative rotation phase per pair
        eigenvalues_r  : (L,)    real part of step eigenvalue  a_t·cos(angle_t)
        eigenvalues_i  : (L,)    imag part of step eigenvalue  a_t·sin(angle_t)
        inputs         : (L,)
    """
    assert N % 2 == 0, "N must be even for block-diagonal rotation"
    rng = torch.Generator()
    rng.manual_seed(seed)

    L = len(x)
    N_pairs = N // 2
    A_log = torch.tensor(-0.3)                  # slight decay, trajectory stays inside unit disk
    B = torch.randn(N, generator=rng) / math.sqrt(N)
    C = torch.zeros(N)
    C[0] = 1.0                                  # read from first real component

    # Different base frequencies per pair — each pair oscillates at its own rate
    theta_base = torch.arange(1, N_pairs + 1, dtype=torch.float32) * (theta_scale / N_pairs)

    hidden_states  = torch.zeros(L, N)
    outputs        = torch.zeros(L)
    phi_seq        = torch.zeros(L, N_pairs)
    eigenvalues_r  = torch.zeros(L)
    eigenvalues_i  = torch.zeros(L)

    h   = torch.zeros(N)
    phi = torch.zeros(N_pairs)                  # running cumulative phase

    for t in range(L):
        delta_t = F.softplus(torch.tensor(x[t].item() + 0.5))
        a_t = torch.exp(delta_t * A_log).item()

        # Data-dependent rotation angle per pair — proportional to positive input
        rot_per_pair = delta_t * theta_base * max(x[t].item(), 0.0)
        phi = phi + rot_per_pair

        # Apply block-diagonal rotation to h  (N_pairs × 2×2 blocks)
        h_rotated = torch.zeros_like(h)
        for k in range(N_pairs):
            cos_k = torch.cos(phi[k]).item()
            sin_k = torch.sin(phi[k]).item()
            h_r = h[2 * k].item()
            h_i = h[2 * k + 1].item()
            h_rotated[2 * k]     = cos_k * h_r - sin_k * h_i
            h_rotated[2 * k + 1] = sin_k * h_r + cos_k * h_i

        # State update: decay + rotate previous state + add current input
        h = a_t * h_rotated + B * x[t]

        # First-pair eigenvalue for locus plot
        angle_0 = (delta_t * theta_base[0] * max(x[t].item(), 0.0)).item()
        eigenvalues_r[t] = a_t * math.cos(angle_0)
        eigenvalues_i[t] = a_t * math.sin(angle_0)

        hidden_states[t] = h.detach()
        outputs[t]       = (C * h).sum()
        phi_seq[t]       = phi.detach()

    return {
        "hidden_states":  hidden_states,
        "outputs":        outputs,
        "phi_seq":        phi_seq,
        "eigenvalues_r":  eigenvalues_r,
        "eigenvalues_i":  eigenvalues_i,
        "inputs":         x,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Trapezoidal vs. Euler discretization
# ═══════════════════════════════════════════════════════════════════════════

def trapezoidal_recurrence(
    x: torch.Tensor,        # (L,) input sequence
    A_val: float = -1.0,    # fixed log-decay scalar
    W_lambda: float = 2.0,  # gate projection weight (controls λ variation)
    N: int = 4,
    seed: int = 42,
) -> dict:
    """
    Compare Euler (Mamba-2) vs. Trapezoidal (Mamba-3) state update.

    Euler    (Mamba-2):
        h_t^E = α_t · h_{t-1}  +  γ_t · B · x_t

    Trapezoidal (Mamba-3):
        h_t^T = α_t · h_{t-1}  +  β_t · B · x_{t-1}  +  γ_t · B · x_t

    Parameters:
        α_t = exp(Δ_t · A)               state-decay
        λ_t = σ(W_lambda · x_t)          data-dependent blend gate
        β_t = (1 − λ_t) · Δ_t · α_t     weight on PREVIOUS input  ← Mamba-3's addition
        γ_t = λ_t · Δ_t                  weight on CURRENT input

    When λ_t ≈ 1:  β_t ≈ 0  →  degrades to Mamba-2 Euler (no previous-input term)
    When λ_t ≈ 0.5:  β_t ≈ γ_t  →  classical trapezoid rule

    Because β_t carries B_{t-1}·x_{t-1} INSIDE the recurrence, the external
    short causal convolution (d_conv=4) of Mamba-1/2 is made redundant.

    Returns dict:
        h_euler     : (L, N)
        h_trap      : (L, N)
        lambda_seq  : (L,)   λ_t values
        delta_seq   : (L,)   Δ_t values
        error_seq   : (L,)   ||h_trap_t − h_euler_t|| / max(||h_euler_t||, ε)
        inputs      : (L,)
    """
    rng = torch.Generator()
    rng.manual_seed(seed)

    L = len(x)
    A = torch.tensor(A_val)
    B = torch.randn(N, generator=rng) / math.sqrt(N)

    h_e    = torch.zeros(N)    # Euler state
    h_t    = torch.zeros(N)    # Trapezoidal state
    x_prev = torch.tensor(0.0)

    h_euler    = torch.zeros(L, N)
    h_trap     = torch.zeros(L, N)
    lambda_seq = torch.zeros(L)
    delta_seq  = torch.zeros(L)
    error_seq  = torch.zeros(L)

    for t in range(L):
        delta_t = F.softplus(torch.tensor(0.5 * x[t].item() + 0.5))
        alpha_t = torch.exp(delta_t * A)
        lam_t   = torch.sigmoid(torch.tensor(W_lambda * x[t].item()))
        beta_t  = (1.0 - lam_t) * delta_t * alpha_t
        gamma_t = lam_t * delta_t

        # Euler: single-point (Mamba-2)
        h_e = alpha_t * h_e + gamma_t * B * x[t]

        # Trapezoidal: blend current and previous input (Mamba-3)
        h_t = alpha_t * h_t + beta_t * B * x_prev + gamma_t * B * x[t]

        err = (h_t - h_e).norm() / (h_e.norm() + 1e-6)

        h_euler[t]    = h_e.detach()
        h_trap[t]     = h_t.detach()
        lambda_seq[t] = lam_t.item()
        delta_seq[t]  = delta_t.item()
        error_seq[t]  = err.item()
        x_prev = x[t]

    return {
        "h_euler":    h_euler,
        "h_trap":     h_trap,
        "lambda_seq": lambda_seq,
        "delta_seq":  delta_seq,
        "error_seq":  error_seq,
        "inputs":     x,
    }


# ═══════════════════════════════════════════════════════════════════════════
# SISO vs. MIMO hidden state comparison
# ═══════════════════════════════════════════════════════════════════════════

def siso_state_sequence(
    x: torch.Tensor,   # (L,) input sequence
    N: int = 4,
    P: int = 4,
    seed: int = 42,
) -> dict:
    """
    SISO (rank-1 outer product) state update.

    Each step:   H_t = α · H_{t-1}  +  outer(b_t, v_t)

    where b_t = W_B · x_t  ∈ R^N   and   v_t = W_V · x_t  ∈ R^P.
    The outer product is rank-1 — each update adds a rank-1 matrix.

    Arithmetic intensity ≈ 2×  (2 FLOPs per byte of H read/written)
    → memory-bound: GPU tensor cores idle.

    Returns dict:
        H_seq  : (L, N, P)  state matrix trace
        final  : (N, P)     final state
    """
    rng = torch.Generator()
    rng.manual_seed(seed)

    alpha = 0.9
    W_B = torch.randn(N, generator=rng) / math.sqrt(N)
    W_V = torch.randn(P, generator=rng) / math.sqrt(P)

    H = torch.zeros(N, P)
    H_seq = torch.zeros(len(x), N, P)

    for t, xt in enumerate(x):
        b_t = W_B * xt        # (N,)
        v_t = W_V * xt        # (P,)
        H = alpha * H + torch.outer(b_t, v_t)   # rank-1 outer product
        H_seq[t] = H.detach()

    return {"H_seq": H_seq, "final": H.detach()}


def mimo_state_sequence(
    x: torch.Tensor,   # (L,) input sequence
    N: int = 4,
    P: int = 4,
    R: int = 2,        # MIMO rank
    seed: int = 42,
) -> dict:
    """
    MIMO (rank-R matmul) state update.

    Each step:   H_t = α · H_{t-1}  +  B_t @ V_t^T

    where B_t ∈ R^{N×R}  and  V_t ∈ R^{P×R}.
    The matmul B_t @ V_t^T  has rank R — richer per-step update.

    Arithmetic intensity ≈ 2R×  (scales with rank)
    → compute-bound at R ≥ 4: tensor cores utilized.

    At R=1 this is numerically identical to SISO.

    Returns dict:
        H_seq  : (L, N, P)  state matrix trace
        final  : (N, P)     final state
    """
    rng = torch.Generator()
    rng.manual_seed(seed + 1)   # different seed to show visual contrast with SISO

    alpha = 0.9
    W_B = torch.randn(N, R, generator=rng) / math.sqrt(N)   # (N, R)
    W_V = torch.randn(P, R, generator=rng) / math.sqrt(P)   # (P, R)

    H = torch.zeros(N, P)
    H_seq = torch.zeros(len(x), N, P)

    for t, xt in enumerate(x):
        B_t = W_B * xt     # (N, R) — broadcast
        V_t = W_V * xt     # (P, R)
        H = alpha * H + B_t @ V_t.T    # rank-R matmul
        H_seq[t] = H.detach()

    return {"H_seq": H_seq, "final": H.detach()}

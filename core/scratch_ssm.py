"""
Selective State Space Model operations — raw PyTorch tensor ops.

Implements the two algorithms from the Mamba paper:
  Algorithm 1 (S4): LTI SSM with fixed parameters (time-invariant)
  Algorithm 2 (S6): Selective SSM with input-dependent parameters (time-varying)

Pedagogical simplifications
────────────────────────────
- Diagonal A matrices (represented as N-dim vectors)
- Single-channel (D=1) inputs for the recurrence/convolution demos
- Sequential recurrence (no hardware-aware parallel scan)
- Random / small hand-crafted parameters — no pretrained weights

All functions return dicts of intermediate tensors (same pattern as
scratch_transformer.py) so every step can be inspected independently.

Key notation (from Mamba paper, Section 2–3)
─────────────────────────────────────────────
  L     sequence length
  N     state dimension  (SSM hidden size, controlled by user)
  D     channel dimension (fixed to 1 in single-channel demos)
  Δ     step size (scalar per channel, or time-varying in S6)
  A     (N,)   diagonal state transition matrix — negative for stability
  B     (N,)   input projection
  C     (N,)   output projection
  Ā, B̄  discretized counterparts of A, B
"""

import math
import numpy as np
import torch
import torch.nn.functional as F
from typing import Tuple


# ═══════════════════════════════════════════════════════════════════════════
# ZOH Discretization
# ═══════════════════════════════════════════════════════════════════════════

def discretize(
    delta: torch.Tensor,   # scalar or (N,)
    A: torch.Tensor,       # (N,) diagonal elements — should be negative
    B: torch.Tensor,       # (N,)
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Zero-Order Hold (ZOH) discretization for a diagonal SSM.

    Converts continuous-time parameters (Δ, A, B) to discrete:

        Ā = exp(Δ · A)                              [elementwise]
        B̄ = (ΔA)⁻¹ · (exp(ΔA) − I) · ΔB
           = (Ā − 1) / A · B                       [elementwise, diagonal case]

    Args:
        delta : step size — scalar or (N,) for per-dimension steps
        A     : (N,) diagonal elements  (negative for stable systems)
        B     : (N,)

    Returns:
        A_bar : (N,)  discretized Ā
        B_bar : (N,)  discretized B̄
    """
    delta_A = delta * A                        # elementwise: (N,)
    A_bar = torch.exp(delta_A)                 # Ā = exp(ΔA)
    # B̄ = (Ā − 1) / A · B  — stable for |ΔA| < ~30
    # Guard against A ≈ 0 with a small eps
    B_bar = (A_bar - 1.0) / (A + 1e-8) * B
    return A_bar, B_bar


# ═══════════════════════════════════════════════════════════════════════════
# LTI SSM — Recurrence (Algorithm 1 / S4)
# ═══════════════════════════════════════════════════════════════════════════

def ssm_recurrence(
    A_bar: torch.Tensor,   # (N,)
    B_bar: torch.Tensor,   # (N,)
    C: torch.Tensor,       # (N,)
    x: torch.Tensor,       # (L,)  scalar input per timestep
) -> dict:
    """
    Single-channel LTI SSM via linear recurrence (Algorithm 1, S4).

        h_t = Ā · h_{t-1} + B̄ · x_t     (elementwise, diagonal Ā)
        y_t = C · h_t                     (dot product)

    Args:
        A_bar, B_bar, C : (N,)
        x               : (L,) scalar input sequence

    Returns dict:
        hidden_states : (L, N)   — h_t for each timestep
        outputs       : (L,)     — y_t = C @ h_t
        inputs        : (L,)     — x  (pass-through for plotting)
    """
    L = x.shape[0]
    N = A_bar.shape[0]

    hidden_states = torch.zeros(L, N)
    outputs = torch.zeros(L)
    h = torch.zeros(N)

    for t in range(L):
        h = A_bar * h + B_bar * x[t]    # elementwise: h ∈ ℝᴺ
        hidden_states[t] = h
        outputs[t] = (C * h).sum()      # y = C · h  (dot product)

    return {
        "hidden_states": hidden_states,
        "outputs": outputs,
        "inputs": x,
    }


# ═══════════════════════════════════════════════════════════════════════════
# LTI SSM — Convolution (Algorithm 1 / S4, equivalent form)
# ═══════════════════════════════════════════════════════════════════════════

def ssm_convolution(
    A_bar: torch.Tensor,   # (N,)
    B_bar: torch.Tensor,   # (N,)
    C: torch.Tensor,       # (N,)
    x: torch.Tensor,       # (L,)
) -> dict:
    """
    Equivalent convolution form for the LTI SSM (Algorithm 1 / S4).

        K[k] = C · Ā^k · B̄              (elementwise, summed over N)
        y    = x * K                     (causal 1-D convolution)

    For an LTI system, the recurrence and convolution modes produce
    identical outputs — this function makes that equivalence visible.

    Args:
        A_bar, B_bar, C : (N,)
        x               : (L,)

    Returns dict:
        kernel  : (L,)  the SSM convolution kernel K[0..L-1]
        outputs : (L,)  y = x * K  (causal)
        inputs  : (L,)
    """
    L = x.shape[0]

    # Build kernel K[k] = C · (Ā^k ⊙ B̄)  for k = 0, 1, …, L-1
    kernel = torch.stack([
        (C * (A_bar ** k) * B_bar).sum()
        for k in range(L)
    ])

    # Causal convolution: y[t] = Σ_{k=0}^{t} K[k] · x[t-k]
    outputs = torch.zeros(L)
    for t in range(L):
        for k in range(t + 1):
            outputs[t] += kernel[k] * x[t - k]

    return {
        "kernel": kernel,
        "outputs": outputs,
        "inputs": x,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Selective SSM — Input-Dependent Parameters (Algorithm 2 / S6)
# ═══════════════════════════════════════════════════════════════════════════

def selective_ssm(
    x: torch.Tensor,           # (L,) scalar input sequence
    A: torch.Tensor,           # (N,) diagonal — fixed parameter (negative)
    W_B: torch.Tensor,         # (N,)  s_B projection weight
    W_C: torch.Tensor,         # (N,)  s_C projection weight
    W_delta: float = 1.0,      # s_Δ scalar weight
    delta_bias: float = 0.3,   # learnable Δ bias
) -> dict:
    """
    Single-channel Selective SSM (Algorithm 2 / S6).

    The key difference from S4: B, C, and Δ are now *functions of the input*:

        B_t    = W_B · x_t                      (N,) per timestep
        C_t    = W_C · x_t                      (N,)
        Δ_t    = softplus(W_delta · x_t + bias) scalar

    Discrete parameters via ZOH (time-varying):
        Ā_t  = exp(Δ_t · A)
        B̄_t  = (Ā_t − 1) / A · B_t

    Recurrence (scan only — no convolution since time-varying):
        h_t = Ā_t · h_{t-1} + B̄_t · x_t
        y_t = C_t · h_t

    Key insight: when x_t ≈ 0 (noise token), B_t ≈ 0, so B̄_t ≈ 0 and
    the hidden state does NOT update — the model selectively ignores noise.

    Args:
        x         : (L,) input — values near 0 = "noise", large = "signal"
        A         : (N,) fixed, negative for stability
        W_B, W_C  : (N,) linear projection weights
        W_delta   : scalar gate-slope weight
        delta_bias: controls base Δ value when input = 0

    Returns dict:
        B_seq         : (L, N)   input-dependent B per timestep
        C_seq         : (L, N)   input-dependent C per timestep
        delta_seq     : (L,)     input-dependent Δ values
        A_bar_seq     : (L, N)   discretized Ā per timestep
        B_bar_seq     : (L, N)   discretized B̄ per timestep
        hidden_states : (L, N)
        outputs       : (L,)
        inputs        : (L,)
    """
    L = x.shape[0]
    N = A.shape[0]

    B_seq         = torch.zeros(L, N)
    C_seq         = torch.zeros(L, N)
    delta_seq     = torch.zeros(L)
    A_bar_seq     = torch.zeros(L, N)
    B_bar_seq     = torch.zeros(L, N)
    hidden_states = torch.zeros(L, N)
    outputs       = torch.zeros(L)

    h = torch.zeros(N)

    for t in range(L):
        xt = x[t]

        # Input-dependent parameters (s_B, s_C, s_Δ)
        B_t     = W_B * xt                                         # (N,)
        C_t     = W_C * xt                                         # (N,)
        delta_t = F.softplus(torch.tensor(W_delta * xt.item() + delta_bias))

        # ZOH discretization (time-varying)
        A_bar_t = torch.exp(delta_t * A)                           # (N,)
        B_bar_t = (A_bar_t - 1.0) / (A + 1e-8) * B_t              # (N,)

        # Recurrence step
        h = A_bar_t * h + B_bar_t * xt
        y_t = (C_t * h).sum()

        B_seq[t]         = B_t
        C_seq[t]         = C_t
        delta_seq[t]     = delta_t
        A_bar_seq[t]     = A_bar_t
        B_bar_seq[t]     = B_bar_t
        hidden_states[t] = h
        outputs[t]       = y_t

    return {
        "B_seq":         B_seq,
        "C_seq":         C_seq,
        "delta_seq":     delta_seq,
        "A_bar_seq":     A_bar_seq,
        "B_bar_seq":     B_bar_seq,
        "hidden_states": hidden_states,
        "outputs":       outputs,
        "inputs":        x,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Theorem 1 — Gated RNN as a Special Case
# ═══════════════════════════════════════════════════════════════════════════

def gated_rnn_sequence(
    x: torch.Tensor,         # (L,) scalar input sequence
    linear_weight: float = 2.0,
    linear_bias: float = 0.0,
) -> dict:
    """
    Theorem 1 (Mamba paper, Sec 3.5): when N=1, A=-1, B=1, s_Δ=Linear(x),
    τ_Δ=softplus, the selective SSM recurrence reduces exactly to:

        g_t = σ( Linear(x_t) )
        h_t = (1 − g_t) · h_{t-1} + g_t · x_t

    This is the classical gated RNN update rule.  The gate g_t controls
    how much of the new input x_t vs. the old state h_{t-1} to keep.

    Args:
        x             : (L,) input sequence
        linear_weight : weight of the gate projection (controls sharpness)
        linear_bias   : bias of the gate projection

    Returns dict:
        gates   : (L,) g_t ∈ (0, 1)
        hiddens : (L,) h_t
        inputs  : (L,)
    """
    L = x.shape[0]
    gates   = torch.zeros(L)
    hiddens = torch.zeros(L)

    h = torch.tensor(0.0)
    for t in range(L):
        g = torch.sigmoid(torch.tensor(linear_weight * x[t].item() + linear_bias))
        h = (1.0 - g) * h + g * x[t]
        gates[t]   = g
        hiddens[t] = h

    return {
        "gates":   gates,
        "hiddens": hiddens,
        "inputs":  x,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Parameter Initialization Helpers
# ═══════════════════════════════════════════════════════════════════════════

def init_ssm_params(N: int, seed: int = 42) -> dict:
    """
    Create stable diagonal SSM parameters for pedagogical demos.

    Follows the S4D-Real initialization:  A_n = -(n+1),  n = 0..N-1

    Returns dict:
        A     : (N,)  negative diagonal elements
        B     : (N,)  input projection
        C     : (N,)  output projection
        W_B   : (N,)  selective B weight
        W_C   : (N,)  selective C weight
    """
    rng = torch.Generator()
    rng.manual_seed(seed)

    # A: S4D-Real style — A_n = -(n+1)
    A = -torch.arange(1, N + 1, dtype=torch.float32)

    # B, C: small random, normalized
    B = torch.randn(N, generator=rng) / math.sqrt(N)
    C = torch.randn(N, generator=rng) / math.sqrt(N)

    # Selective projections: slightly larger to make selectivity visible
    W_B = torch.randn(N, generator=rng) / math.sqrt(N) * 2.0
    W_C = torch.randn(N, generator=rng) / math.sqrt(N) * 2.0

    return {"A": A, "B": B, "C": C, "W_B": W_B, "W_C": W_C}

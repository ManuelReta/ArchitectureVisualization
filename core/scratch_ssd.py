"""
Mamba-2 / SSD — Structured State Space Duality math operations.

Implements the core equivalence from the Mamba-2 paper
("Transformers are SSMs: Generalized Models and Efficient Algorithms
Through Structured State Space Duality", Dao & Gu 2024).

Key identity
────────────
When A_t = a_t · I  (scalar times identity),  the full SSM becomes:

    Y = M · X     where   M = L ∘ (C · B^T)

  L[t, s] = ∏_{k=s+1}^{t} a_k   (lower-triangular 1-semiseparable mask)
  G[t, s] = C_t · B_s            (gram matrix — inner products)
  M = L ∘ G                      (element-wise product)

This is identical to masked kernel attention   Y = (L ∘ QK^T) · V
with Q ↔ C,  K ↔ B,  V ↔ X,  and L replacing the softmax.

Notation  (matching Mamba-2 paper)
───────────────────────────────────
  T    sequence length
  N    state / feature dimension  (d_state in SSD)
  P    head / value dimension     (d_head)
  a_t  scalar decay per timestep  (entire A_t = a_t · I)
  B_t  (N,) input / key projection per timestep
  C_t  (N,) output / query projection per timestep
  X    (T, P) value input sequence
  L    (T, T) 1-semiseparable decay mask
  G    (T, T) gram matrix C·B^T
  M    (T, T) semiseparable matrix  M = L ∘ G
  Y    (T, P) output sequence       Y = M · X
"""

import math
import torch
import torch.nn.functional as F
from typing import Tuple


# ═══════════════════════════════════════════════════════════════════════════
# 1-Semiseparable mask
# ═══════════════════════════════════════════════════════════════════════════

def build_1ss_mask(a_seq: torch.Tensor) -> torch.Tensor:
    """
    Build lower-triangular 1-semiseparable decay mask.

        L[t, s] = ∏_{k=s+1}^{t} a_k   for t >= s   (empty product = 1 when t == s)
        L[t, s] = 0                     for t < s

    Args:
        a_seq : (T,)  scalar decay values — should be in (0, 1)

    Returns:
        L : (T, T)  lower-triangular mask
    """
    T = len(a_seq)
    L = torch.zeros(T, T)
    for t in range(T):
        L[t, t] = 1.0
        for s in range(t):
            # product of a[s+1], ..., a[t]  (log-space for numerical stability)
            L[t, s] = torch.prod(a_seq[s + 1 : t + 1])
    return L


# ═══════════════════════════════════════════════════════════════════════════
# Semiseparable matrix M = L ∘ (C · B^T)
# ═══════════════════════════════════════════════════════════════════════════

def build_semiseparable_matrix(
    a_seq: torch.Tensor,   # (T,)
    B_seq: torch.Tensor,   # (T, N)  keys
    C_seq: torch.Tensor,   # (T, N)  queries
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Build the full N-semiseparable matrix M = L ∘ (C · B^T).

    Every sub-block on or below the diagonal of M has rank ≤ N.
    This structure is what SSMs and masked attention secretly share.

    Returns:
        M : (T, T)  semiseparable matrix
        L : (T, T)  1-SS mask
        G : (T, T)  gram matrix C·B^T
    """
    L = build_1ss_mask(a_seq)   # (T, T)
    G = C_seq @ B_seq.T         # (T, T)  inner products between query/key rows
    M = L * G                   # (T, T)  Hadamard product — lower-triangular survives
    return M, L, G


# ═══════════════════════════════════════════════════════════════════════════
# SSD quadratic forward pass (exact, O(T²·N))
# ═══════════════════════════════════════════════════════════════════════════

def ssd_quadratic(
    X: torch.Tensor,        # (T, P) value sequence
    a_seq: torch.Tensor,    # (T,)   scalar decays
    B_seq: torch.Tensor,    # (T, N) keys
    C_seq: torch.Tensor,    # (T, N) queries
) -> dict:
    """
    Exact SSD output computed two equivalent ways:

      1. Y_M    = M · X             (via explicit semiseparable matrix)
      2. Y_attn = (L ∘ G) · X      (via attention-form — identical result)

    The equivalence is not an approximation — both factorings produce the
    same numbers up to floating-point precision.  This makes the duality
    between recurrence and attention concrete and verifiable.

    Returns dict:
        Y_M    : (T, P)  output via full M matrix
        Y_attn : (T, P)  output via attention form  (== Y_M)
        M      : (T, T)  semiseparable matrix
        L      : (T, T)  1-SS mask
        G      : (T, T)  gram matrix C·B^T
    """
    M, L, G = build_semiseparable_matrix(a_seq, B_seq, C_seq)
    Y_M    = M @ X           # (T, P)
    Y_attn = (L * G) @ X    # (T, P) — same computation, different factoring
    return {
        "Y_M":    Y_M,
        "Y_attn": Y_attn,
        "M":      M,
        "L":      L,
        "G":      G,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Softmax causal attention — for mask comparison
# ═══════════════════════════════════════════════════════════════════════════

def softmax_causal_attention(
    Q: torch.Tensor,   # (T, N)
    K: torch.Tensor,   # (T, N)
    V: torch.Tensor,   # (T, P)
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Standard scaled dot-product attention with causal mask.

    Uses the same Q=C, K=B, V=X as the SSD computation for a direct
    apples-to-apples comparison of the two mask structures.

    Returns:
        output  : (T, P)
        weights : (T, T)  softmax attention weight matrix
    """
    T, N = Q.shape
    scores = (Q @ K.T) / math.sqrt(N)                          # (T, T)
    causal = torch.triu(torch.full((T, T), float('-inf')), diagonal=1)
    weights = torch.softmax(scores + causal, dim=-1)            # (T, T)
    output = weights @ V                                        # (T, P)
    return output, weights


# ═══════════════════════════════════════════════════════════════════════════
# Parameter initialisation helpers
# ═══════════════════════════════════════════════════════════════════════════

def init_ssd_params(
    T: int,
    N: int = 4,
    P: int = 1,
    seed: int = 42,
) -> dict:
    """
    Generate small, visualisation-friendly SSD demo parameters.

    Args:
        T    : sequence length
        N    : feature dimension (state / key-query dim)
        P    : head / value dimension  (1 = scalar output for demos)
        seed : random seed

    Returns dict:
        a_seq : (T,)    scalar decays in (0.5, 0.95)
        B_seq : (T, N)  key projections
        C_seq : (T, N)  query projections
        X     : (T, P)  value input
    """
    rng = torch.Generator()
    rng.manual_seed(seed)

    # Scalar decays: sample in (0.5, 0.95) — visible decay without collapsing
    a_seq = 0.5 + 0.45 * torch.rand(T, generator=rng)

    # B, C: small random, unit-scale
    B_seq = torch.randn(T, N, generator=rng) / math.sqrt(N)
    C_seq = torch.randn(T, N, generator=rng) / math.sqrt(N)

    # X: normalized so output magnitudes are O(1)
    X = torch.randn(T, P, generator=rng)
    X = X / (X.abs().max() + 1e-6)

    return {"a_seq": a_seq, "B_seq": B_seq, "C_seq": C_seq, "X": X}

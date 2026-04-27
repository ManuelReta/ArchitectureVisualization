"""
Transformer operations implemented as raw PyTorch tensor ops.

When called with weights extracted from T5-small, the intermediate tensors
and outputs directly correspond to what T5 computes internally — making the
math visible and verifiable.

T5-small constants
──────────────────
  d_model  = 512      embedding / residual stream dimension
  n_heads  = 8        attention heads
  d_kv     = 64       key/value dimension per head  (d_model // n_heads)
  d_ff     = 2048     FFN inner dimension           (4 × d_model)
  n_layers = 6        encoder layers

Architecture notes
──────────────────
- Pre-Norm: LayerNorm is applied BEFORE each sublayer, not after.
- T5LayerNorm: RMSNorm (only scale weight, no bias, no mean-centering).
- No positional embeddings: T5 uses relative position bias instead.
  For pedagogy we expose standard sinusoidal PE separately.
- Attention: no bias terms in Q/K/V/O projections.
- FFN: Dense-ReLU-Dense (no gating in t5-small).
"""

import math
import numpy as np
import torch
from typing import List, Optional

# ── T5-small defaults ────────────────────────────────────────────────────────
D_MODEL = 512
N_HEADS = 8
D_KV = 64
D_FF = 2048


# ═══════════════════════════════════════════════════════════════════════════
# Positional encoding  (standard sinusoidal — for educational display)
# ═══════════════════════════════════════════════════════════════════════════

def sinusoidal_positional_encoding(seq_len: int, d_model: int) -> torch.Tensor:
    """
    Standard sinusoidal PE from 'Attention Is All You Need'.

        PE[pos, 2i]   = sin(pos / 10000^{2i / d_model})
        PE[pos, 2i+1] = cos(pos / 10000^{2i / d_model})

    NOTE: T5 does NOT add positional embeddings to token embeddings;
    it uses relative position bias inside the attention layers instead.
    This function exists purely for educational comparison.

    Returns: Tensor [seq_len, d_model]
    """
    pe = torch.zeros(seq_len, d_model)
    pos = torch.arange(seq_len, dtype=torch.float).unsqueeze(1)          # [seq, 1]
    div = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float)
        * (-math.log(10000.0) / d_model)
    )
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


# ═══════════════════════════════════════════════════════════════════════════
# Normalisation
# ═══════════════════════════════════════════════════════════════════════════

def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    T5LayerNorm = RMSNorm.  No bias, no mean shift.

        y = x / RMS(x)  ⊙  weight,   RMS(x) = sqrt( mean(x²) + ε )

    Args:
        x      : [..., d_model]
        weight : [d_model]   learned scale (γ)
    Returns: same shape as x
    """
    rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + eps)
    return weight * (x / rms)


# ═══════════════════════════════════════════════════════════════════════════
# Scaled dot-product attention  (single head, step-by-step)
# ═══════════════════════════════════════════════════════════════════════════

def scaled_dot_product_attention(
    Q: torch.Tensor,            # [seq_q, d_k]
    K: torch.Tensor,            # [seq_k, d_k]
    V: torch.Tensor,            # [seq_k, d_v]
    mask: Optional[torch.Tensor] = None,
) -> dict:
    """
    Compute scaled dot-product attention for a *single head*.

    All five intermediate tensors are returned so every step can be
    inspected and visualised independently.

    Returns dict:
        Q              [seq_q, d_k]
        K              [seq_k, d_k]
        V              [seq_k, d_v]
        raw_scores     [seq_q, seq_k]  = Q @ Kᵀ
        scale          float           = √d_k
        scaled_scores  [seq_q, seq_k]  = raw_scores / scale
        attn_weights   [seq_q, seq_k]  = softmax(scaled_scores)
        output         [seq_q, d_v]    = attn_weights @ V
    """
    d_k = Q.shape[-1]
    scale = math.sqrt(d_k)

    raw_scores = Q @ K.T                         # Step 2: QKᵀ
    scaled_scores = raw_scores / scale            # Step 3: scale

    if mask is not None:
        scaled_scores = scaled_scores.masked_fill(mask == 0, float("-inf"))

    attn_weights = torch.softmax(scaled_scores, dim=-1)   # Step 4: softmax
    output = attn_weights @ V                              # Step 5: ×V

    return {
        "Q": Q,
        "K": K,
        "V": V,
        "raw_scores": raw_scores,
        "scale": scale,
        "scaled_scores": scaled_scores,
        "attn_weights": attn_weights,
        "output": output,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Multi-head attention  (uses T5 weight format)
# ═══════════════════════════════════════════════════════════════════════════

def multi_head_attention(
    X: torch.Tensor,        # [seq_len, d_model]
    W_q: torch.Tensor,      # [n_heads * d_kv, d_model]  (nn.Linear weight, transposed)
    W_k: torch.Tensor,      # [n_heads * d_kv, d_model]
    W_v: torch.Tensor,      # [n_heads * d_kv, d_model]
    W_o: torch.Tensor,      # [d_model, n_heads * d_kv]
    n_heads: int = N_HEADS,
    d_kv: int = D_KV,
    mask: Optional[torch.Tensor] = None,
) -> dict:
    """
    Multi-head attention using T5-style (no-bias) weight matrices.

    Breakdown of shapes for t5-small:
        W_q/k/v : [512, 512]   (n_heads * d_kv = 8 * 64 = 512)
        W_o     : [512, 512]

    Returns dict with every per-head intermediate for full transparency:
        Q_all, K_all, V_all         [seq, n_heads * d_kv]  (pre-split)
        Q_heads, K_heads, V_heads   [n_heads, seq, d_kv]
        head_results                list of n_heads dicts from scaled_dot_product_attention
        head_outputs                [seq, n_heads, d_kv]   (stacked head outputs)
        concat_output               [seq, n_heads * d_kv]  (flattened)
        final_output                [seq, d_model]         (after W_o projection)
    """
    seq_len = X.shape[0]

    # Linear projections (all heads at once)
    Q_all = X @ W_q.T   # [seq, n_heads * d_kv]
    K_all = X @ W_k.T
    V_all = X @ W_v.T

    # Reshape to separate heads: [n_heads, seq, d_kv]
    Q_heads = Q_all.view(seq_len, n_heads, d_kv).transpose(0, 1)
    K_heads = K_all.view(seq_len, n_heads, d_kv).transpose(0, 1)
    V_heads = V_all.view(seq_len, n_heads, d_kv).transpose(0, 1)

    # Per-head attention
    head_results = []
    for h in range(n_heads):
        result = scaled_dot_product_attention(Q_heads[h], K_heads[h], V_heads[h], mask)
        head_results.append(result)

    # Concatenate: [seq, n_heads * d_kv]
    head_outputs = torch.stack([r["output"] for r in head_results], dim=1)  # [seq, n_heads, d_kv]
    concat_output = head_outputs.reshape(seq_len, n_heads * d_kv)

    # Output projection
    final_output = concat_output @ W_o.T    # [seq, d_model]

    return {
        "Q_all": Q_all,
        "K_all": K_all,
        "V_all": V_all,
        "Q_heads": Q_heads,
        "K_heads": K_heads,
        "V_heads": V_heads,
        "head_results": head_results,
        "head_outputs": head_outputs,
        "concat_output": concat_output,
        "final_output": final_output,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Feed-Forward Network
# ═══════════════════════════════════════════════════════════════════════════

def feed_forward(
    x: torch.Tensor,        # [seq, d_model]
    W_in: torch.Tensor,     # [d_ff, d_model]
    W_out: torch.Tensor,    # [d_model, d_ff]
) -> dict:
    """
    Point-wise FFN: FFN(x) = W_out · ReLU(W_in · x)

    The 4× expansion (d_model→d_ff) then contraction (d_ff→d_model)
    provides representational capacity without increasing quadratic
    complexity in the attention step.

    Returns dict:
        input        [seq, d_model]
        pre_act      [seq, d_ff]    linear expansion, before ReLU
        post_act     [seq, d_ff]    after ReLU (sparse — most values ≥ 0)
        output       [seq, d_model] after contraction
    """
    pre_act = x @ W_in.T            # expand
    post_act = torch.relu(pre_act)  # ReLU sparsity
    output = post_act @ W_out.T     # contract
    return {"input": x, "pre_act": pre_act, "post_act": post_act, "output": output}


# ═══════════════════════════════════════════════════════════════════════════
# Full encoder block (single layer)
# ═══════════════════════════════════════════════════════════════════════════

def encoder_layer(
    X: torch.Tensor,
    layer_weights: dict,
    n_heads: int = N_HEADS,
    d_kv: int = D_KV,
) -> dict:
    """
    One complete T5 encoder block (pre-norm architecture):

        x  ← x  +  Attention( RMSNorm(x) )
        x  ← x  +  FFN( RMSNorm(x) )

    layer_weights keys:
        W_q, W_k, W_v, W_o   attention projections
        W_in, W_out           FFN weights
        ln_attn, ln_ffn       RMSNorm scale vectors

    Returns dict with all intermediate tensors for visualisation.
    """
    # ── Attention sub-block ──────────────────────────────────────────────
    normed_for_attn = rms_norm(X, layer_weights["ln_attn"])

    attn_out = multi_head_attention(
        normed_for_attn,
        layer_weights["W_q"],
        layer_weights["W_k"],
        layer_weights["W_v"],
        layer_weights["W_o"],
        n_heads=n_heads,
        d_kv=d_kv,
    )

    X_after_attn = X + attn_out["final_output"]   # residual

    # ── FFN sub-block ────────────────────────────────────────────────────
    normed_for_ffn = rms_norm(X_after_attn, layer_weights["ln_ffn"])

    ffn_out = feed_forward(normed_for_ffn, layer_weights["W_in"], layer_weights["W_out"])

    X_out = X_after_attn + ffn_out["output"]       # residual

    return {
        "input": X,
        "normed_for_attn": normed_for_attn,
        "attn_out": attn_out,
        "after_attn": X_after_attn,
        "normed_for_ffn": normed_for_ffn,
        "ffn_out": ffn_out,
        "output": X_out,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Stacked encoder
# ═══════════════════════════════════════════════════════════════════════════

def encoder_stack(
    X: torch.Tensor,
    all_layer_weights: list,
    n_layers: Optional[int] = None,
    n_heads: int = N_HEADS,
    d_kv: int = D_KV,
) -> List[np.ndarray]:
    """
    Run N encoder layers and collect hidden states at each depth.

    Returns list of numpy arrays:
        hidden_states[0]   = raw embedding input  (before any encoder block)
        hidden_states[i]   = output of encoder block i   (i = 1 .. n_layers)
    """
    if n_layers is None:
        n_layers = len(all_layer_weights)

    n_layers = min(n_layers, len(all_layer_weights))
    hidden_states = [X.detach().numpy()]

    current = X
    for i in range(n_layers):
        with torch.no_grad():
            result = encoder_layer(current, all_layer_weights[i], n_heads=n_heads, d_kv=d_kv)
        current = result["output"]
        hidden_states.append(current.detach().numpy())

    return hidden_states


# ═══════════════════════════════════════════════════════════════════════════
# LSTM from scratch  (for baseline comparison)
# ═══════════════════════════════════════════════════════════════════════════

def lstm_step(
    x_t: torch.Tensor,     # [input_size]
    h_prev: torch.Tensor,  # [hidden_size]
    c_prev: torch.Tensor,  # [hidden_size]
    W_i: torch.Tensor,     # [4 * hidden_size, input_size]  (all gates stacked)
    W_h: torch.Tensor,     # [4 * hidden_size, hidden_size]
    b: torch.Tensor,       # [4 * hidden_size]
    hidden_size: int,
) -> dict:
    """Single LSTM step — returns gate values and new hidden/cell states."""
    gates = x_t @ W_i.T + h_prev @ W_h.T + b  # [4 * hidden_size]

    i_gate = torch.sigmoid(gates[:hidden_size])
    f_gate = torch.sigmoid(gates[hidden_size:2 * hidden_size])
    g_gate = torch.tanh(gates[2 * hidden_size:3 * hidden_size])
    o_gate = torch.sigmoid(gates[3 * hidden_size:])

    c_new = f_gate * c_prev + i_gate * g_gate
    h_new = o_gate * torch.tanh(c_new)

    return {
        "input_gate": i_gate, "forget_gate": f_gate,
        "cell_gate": g_gate,  "output_gate": o_gate,
        "cell_state": c_new,  "hidden_state": h_new,
    }


def lstm_sequence(
    X: torch.Tensor,       # [seq_len, input_size]
    W_i: torch.Tensor,     # [4 * hidden_size, input_size]
    W_h: torch.Tensor,     # [4 * hidden_size, hidden_size]
    b: torch.Tensor,       # [4 * hidden_size]
    hidden_size: int,
) -> dict:
    """
    Run a full sequence through a one-layer LSTM from scratch.
    Returns all gate activations and states for visualisation.
    """
    seq_len = X.shape[0]
    h = torch.zeros(hidden_size)
    c = torch.zeros(hidden_size)

    hidden_states, cell_states = [], []
    gates_i, gates_f, gates_g, gates_o = [], [], [], []

    for t in range(seq_len):
        step = lstm_step(X[t], h, c, W_i, W_h, b, hidden_size)
        h, c = step["hidden_state"], step["cell_state"]
        hidden_states.append(h.clone())
        cell_states.append(c.clone())
        gates_i.append(step["input_gate"].clone())
        gates_f.append(step["forget_gate"].clone())
        gates_g.append(step["cell_gate"].clone())
        gates_o.append(step["output_gate"].clone())

    return {
        "hidden_states": torch.stack(hidden_states),   # [seq, hidden]
        "cell_states":   torch.stack(cell_states),
        "gates_i": torch.stack(gates_i),
        "gates_f": torch.stack(gates_f),
        "gates_g": torch.stack(gates_g),
        "gates_o": torch.stack(gates_o),
    }

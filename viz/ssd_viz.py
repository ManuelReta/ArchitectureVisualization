"""
Mamba-2 / SSD visualisations — Plotly figures for pages/09_mamba2_ssd.py.

Color scheme  (consistent with ssm_viz.py):
    C_A      = "#6366F1"   indigo  — state matrix / decay
    C_B      = "#10B981"   green   — input / key projection B
    C_C      = "#F59E0B"   amber   — output / query projection C
    C_DELTA  = "#EC4899"   pink    — step size Δ
    C_HIDDEN = "#3B82F6"   blue    — hidden state / SSM output
    C_INPUT  = "#8B5CF6"   purple  — input X / value
    C_OUTPUT = "#06B6D4"   cyan    — output Y
    C_GATE   = "#EF4444"   red     — gating / attention
    C_CHUNK  = "#22C55E"   green   — diagonal / intra-chunk blocks
    C_OFFDIAG= "#94A3B8"   slate   — off-diagonal / inter-chunk blocks
"""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch

# ── Colour constants ─────────────────────────────────────────────────────────
C_A       = "#6366F1"
C_B       = "#10B981"
C_C       = "#F59E0B"
C_DELTA   = "#EC4899"
C_HIDDEN  = "#3B82F6"
C_INPUT   = "#8B5CF6"
C_OUTPUT  = "#06B6D4"
C_GATE    = "#EF4444"
C_CHUNK   = "#22C55E"
C_OFFDIAG = "#94A3B8"

_LAYOUT = dict(margin=dict(l=60, r=30, t=50, b=50), template="plotly_white")


def _np(t):
    if hasattr(t, "detach"):
        return t.detach().cpu().numpy()
    return np.asarray(t)


# ═══════════════════════════════════════════════════════════════════════════
# § ① Learned Δ and decay distribution
# ═══════════════════════════════════════════════════════════════════════════

def plot_decay_distribution(A_bar_vals, dt_bias, source_label: str):
    """
    Two-panel histogram showing the distribution of learned A_bar (memory
    retention) and Δ bias values across all d_inner channels.

    Source: pretrained mamba-130m weights, or random fallback.

    Args:
        A_bar_vals  : (d_inner,)  per-channel decay  ∈ (0, 1)
        dt_bias     : (d_inner,)  Δ projection bias (raw, pre-softplus)
        source_label: str shown in subtitle

    Returns: go.Figure (2 panels)
    """
    a = _np(A_bar_vals)
    d = _np(dt_bias)

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=[
            "Memory retention  Ā  (per channel, at rest)",
            "Δ bias  (raw, pre-softplus)",
        ],
        horizontal_spacing=0.12,
    )

    # Panel 1: A_bar histogram — annotate slow vs fast channels
    fig.add_trace(go.Histogram(
        x=a, nbinsx=40,
        marker_color=C_A, opacity=0.85,
        name="Ā distribution",
    ), row=1, col=1)
    fig.add_vline(x=0.5, line_dash="dot", line_color="#9CA3AF",
                  annotation_text="0.5 midpoint",
                  annotation_position="top right", row=1, col=1)

    # Panel 2: dt_bias histogram
    fig.add_trace(go.Histogram(
        x=d, nbinsx=40,
        marker_color=C_DELTA, opacity=0.85,
        name="Δ bias",
    ), row=1, col=2)

    fig.update_layout(
        height=280,
        title_text=f"Learned parameter distributions  —  {source_label}",
        showlegend=False,
        **_LAYOUT,
    )
    fig.update_xaxes(title_text="Ā value  (close to 1 = long memory)", row=1, col=1)
    fig.update_xaxes(title_text="Δ bias value", row=1, col=2)
    fig.update_yaxes(title_text="Count of channels", row=1, col=1)

    # Annotations
    fig.add_annotation(
        text="slow decay<br>(long memory)", xref="x", yref="paper",
        x=0.95, y=0.88, showarrow=False,
        font=dict(size=10, color="#1D4ED8"), row=1, col=1,
    )
    fig.add_annotation(
        text="fast decay<br>(local only)", xref="x", yref="paper",
        x=0.05, y=0.88, showarrow=False,
        font=dict(size=10, color="#B91C1C"), row=1, col=1,
    )
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# § ② Semiseparable matrix and 1-SS mask
# ═══════════════════════════════════════════════════════════════════════════

def plot_semiseparable_matrix(M, tokens):
    """
    Heatmap of the full (T×T) semiseparable matrix M = L ∘ (C·B^T).

    Every sub-block on or below the diagonal has rank ≤ N — the N-semiseparable
    structure that defines SSMs and connects them to masked attention.

    Args:
        M      : (T, T)
        tokens : list[str]

    Returns: go.Figure
    """
    m = _np(M)
    T = m.shape[0]
    abs_max = max(np.abs(m).max(), 1e-6)

    fig = go.Figure(go.Heatmap(
        z=m,
        x=tokens, y=tokens,
        colorscale="RdBu_r",
        zmid=0.0, zmin=-abs_max, zmax=abs_max,
        colorbar=dict(title="M value", thickness=12),
    ))
    # Draw lower-triangular boundary annotation
    fig.update_layout(
        title="Semiseparable matrix  M = L ∘ (C·Bᵀ)  —  lower-triangular, rank ≤ N sub-blocks",
        xaxis_title="Source token  s  (key/B)",
        yaxis_title="Output token  t  (query/C)",
        height=max(320, T * 40 + 80),
        yaxis_autorange="reversed",
        **_LAYOUT,
    )
    return fig


def plot_1ss_mask_comparison(M, L_mask, tokens):
    """
    Side-by-side: the gram matrix G = C·B^T and the 1-SS decay mask L.
    Their element-wise product gives M.

    Args:
        M      : (T, T)  semiseparable matrix
        L_mask : (T, T)  1-SS mask
        tokens : list[str]

    Returns: go.Figure (2 columns)
    """
    m = _np(M)
    lm = _np(L_mask)

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["1-SS mask  L  (exponential decay)", "M = L ∘ G  (full semiseparable)"],
        horizontal_spacing=0.12,
    )
    abs_max = max(np.abs(m).max(), np.abs(lm).max(), 1e-6)

    for col, (mat, title) in enumerate([(lm, "L"), (m, "M")], start=1):
        fig.add_trace(go.Heatmap(
            z=mat, x=tokens, y=tokens,
            colorscale="Blues" if col == 1 else "RdBu_r",
            zmid=0.0 if col == 2 else None,
            zmin=0.0 if col == 1 else -abs_max,
            zmax=abs_max,
            colorbar=dict(thickness=10, x=1.02 if col == 2 else 0.44, len=0.8, title=title),
            name=title,
        ), row=1, col=col)

    fig.update_layout(
        height=max(300, len(tokens) * 38 + 80),
        **_LAYOUT,
    )
    fig.update_yaxes(autorange="reversed")
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# § ③ SSD vs. attention equivalence
# ═══════════════════════════════════════════════════════════════════════════

def plot_ssd_vs_attention_equivalence(Y_M, Y_attn, tokens):
    """
    Overlay proving that Y = M·X (via semiseparable matrix) and
    Y = (L ∘ G)·X (via attention form) are numerically identical.

    Args:
        Y_M    : (T,) or (T, 1)  — via M matrix
        Y_attn : (T,) or (T, 1)  — via attention form
        tokens : list[str]

    Returns: go.Figure
    """
    y_m  = _np(Y_M).ravel()
    y_a  = _np(Y_attn).ravel()
    max_err = float(np.max(np.abs(y_m - y_a)))

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=tokens, y=y_m,
        mode="lines+markers",
        name="Via M matrix  (y = M·x)",
        line=dict(color=C_HIDDEN, width=3),
        marker=dict(size=9, symbol="circle"),
    ))
    fig.add_trace(go.Scatter(
        x=tokens, y=y_a,
        mode="lines+markers",
        name="Via attention form  (y = (L∘G)·X)",
        line=dict(color=C_C, width=2, dash="dash"),
        marker=dict(size=9, symbol="x"),
    ))
    fig.update_layout(
        title=f"Recurrence form = Attention form  ✓  (max |diff| = {max_err:.2e})",
        xaxis_title="Token",
        yaxis_title="Output value",
        height=280,
        legend=dict(orientation="h", x=0, y=1.14),
        **_LAYOUT,
    )
    return fig


def plot_mask_comparison(causal_mask, softmax_weights, ssd_L, tokens):
    """
    Three-panel comparison of:
      1. Causal (binary) mask  — which positions can attend
      2. Softmax attention weights — normalized, data-dependent
      3. SSD L mask — data-dependent exponential decay (no normalization)

    Placing these side-by-side shows where SSMs sit between RNNs and Transformers.

    Args:
        causal_mask      : (T, T)  binary lower-triangular
        softmax_weights  : (T, T)  from softmax_causal_attention
        ssd_L            : (T, T)  from build_1ss_mask
        tokens           : list[str]

    Returns: go.Figure (3 columns)
    """
    c  = _np(causal_mask)
    sw = _np(softmax_weights)
    sl = _np(ssd_L)

    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=[
            "Causal mask  (binary)",
            "Softmax attention  (normalised rows)",
            "SSD mask  L  (input-dependent decay)",
        ],
        horizontal_spacing=0.08,
    )

    for col, (mat, cs) in enumerate([(c, "Greys"), (sw, "Blues"), (sl, "YlOrRd")], start=1):
        fig.add_trace(go.Heatmap(
            z=mat, x=tokens, y=tokens,
            colorscale=cs,
            zmin=0.0, zmax=mat.max() if mat.max() > 0 else 1.0,
            showscale=(col == 3),
            colorbar=dict(thickness=10, x=1.01, len=0.8),
            name=["Causal", "Softmax", "SSD L"][col - 1],
        ), row=1, col=col)

    fig.update_layout(
        height=max(280, len(tokens) * 35 + 80),
        **_LAYOUT,
    )
    fig.update_yaxes(autorange="reversed")
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# § ④ Block decomposition
# ═══════════════════════════════════════════════════════════════════════════

def plot_block_decomposition(M, block_size: int, tokens):
    """
    Heatmap of M with diagonal blocks (intra-chunk, computed via quadratic
    attention) highlighted in their original colours, and off-diagonal blocks
    (inter-chunk, low-rank) desaturated.

    Diagonal  blocks: filled with actual M values (bright)
    Off-diag  blocks: filled with actual M values × 0.35 (muted)
    Block boundaries: white separating lines

    Args:
        M          : (T, T)
        block_size : int — should divide T
        tokens     : list[str]

    Returns: go.Figure
    """
    m = _np(M)
    T = m.shape[0]
    abs_max = max(np.abs(m).max(), 1e-6)

    # Build display matrix: full M but off-diagonal blocks are a custom annotation mask
    display = m.copy()

    fig = go.Figure(go.Heatmap(
        z=display,
        x=tokens, y=tokens,
        colorscale="RdBu_r",
        zmid=0.0, zmin=-abs_max, zmax=abs_max,
        colorbar=dict(title="M value", thickness=12),
        name="M",
    ))

    # Shade off-diagonal blocks with a semi-transparent overlay annotation
    n_blocks = max(T // block_size, 1)
    for bi in range(n_blocks):
        for bj in range(n_blocks):
            if bi == bj:
                continue   # diagonal: keep bright, just draw border
            # Off-diagonal annotation: draw a light grey rectangle
            x0, x1 = bj * block_size - 0.5, (bj + 1) * block_size - 0.5
            y0, y1 = bi * block_size - 0.5, (bi + 1) * block_size - 0.5
            fig.add_shape(
                type="rect", x0=x0, x1=x1, y0=y0, y1=y1,
                fillcolor="rgba(200,200,210,0.55)",
                line=dict(color="white", width=1),
                layer="above",
            )

    # Draw block boundaries
    for b in range(1, n_blocks):
        pos = b * block_size - 0.5
        fig.add_shape(type="line", x0=pos, x1=pos, y0=-0.5, y1=T - 0.5,
                      line=dict(color="white", width=2), layer="above")
        fig.add_shape(type="line", x0=-0.5, x1=T - 0.5, y0=pos, y1=pos,
                      line=dict(color="white", width=2), layer="above")

    fig.update_layout(
        title=f"Block decomposition  (block size Q={block_size})  —  bright=intra-chunk matmul  /  muted=inter-chunk scan",
        xaxis_title="Source token  s",
        yaxis_title="Output token  t",
        height=max(320, T * 40 + 80),
        yaxis_autorange="reversed",
        **_LAYOUT,
    )
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# § ⑤ Arithmetic intensity comparison
# ═══════════════════════════════════════════════════════════════════════════

def plot_arithmetic_intensity():
    """
    Static bar chart comparing arithmetic intensity (ops/byte) for
    Mamba-1 scan, SSD chunked matmul, and FlashAttention-2.

    Annotates the GPU tensor core threshold (~50 ops/byte).

    Returns: go.Figure
    """
    labels = [
        "Mamba-1\nscan",
        "SSD chunked\nmatmul",
        "FlashAttention-2",
        "Tensor core\nthreshold",
    ]
    values = [2.5, 22.0, 40.0, 50.0]
    colors = [C_GATE, C_CHUNK, C_HIDDEN, "rgba(0,0,0,0)"]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=labels[:3], y=values[:3],
        marker_color=colors[:3],
        name="Arithmetic intensity",
        text=[f"{v:.0f} ops/byte" for v in values[:3]],
        textposition="outside",
    ))
    # Tensor core threshold line
    fig.add_hline(
        y=50.0, line_dash="dot", line_color="#1F2937", line_width=2,
        annotation_text="GPU tensor core threshold  (~50 ops/byte)",
        annotation_position="top right",
        annotation_font=dict(size=11, color="#1F2937"),
    )
    fig.update_layout(
        title="Arithmetic intensity  (higher = GPU-efficient, compute-bound)",
        yaxis_title="ops / byte of memory moved",
        height=300,
        showlegend=False,
        **_LAYOUT,
    )
    return fig

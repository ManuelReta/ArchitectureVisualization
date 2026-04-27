"""
SSM / Mamba visualisations — Plotly figures for pages/08_mamba_ssm.py.

All functions return go.Figure; render with:
    st.plotly_chart(fig, use_container_width=True)

Color scheme (extends attention_viz palette):
    C_A      = "#6366F1"   indigo  — state matrix A / Ā
    C_B      = "#10B981"   green   — input matrix B / B̄
    C_C      = "#F59E0B"   amber   — output matrix C
    C_DELTA  = "#EC4899"   pink    — step size Δ
    C_HIDDEN = "#3B82F6"   blue    — hidden state h
    C_INPUT  = "#8B5CF6"   purple  — input signal x
    C_OUTPUT = "#06B6D4"   cyan    — output y
    C_GATE   = "#EF4444"   red     — gating
    C_SIGNAL = "#22C55E"   bright green — relevant signal tokens
    C_NOISE  = "#94A3B8"   slate  — noise tokens
"""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch

# ── Colour constants ─────────────────────────────────────────────────────────
C_A      = "#6366F1"
C_B      = "#10B981"
C_C      = "#F59E0B"
C_DELTA  = "#EC4899"
C_HIDDEN = "#3B82F6"
C_INPUT  = "#8B5CF6"
C_OUTPUT = "#06B6D4"
C_GATE   = "#EF4444"
C_SIGNAL = "#22C55E"
C_NOISE  = "#94A3B8"

_LAYOUT = dict(margin=dict(l=60, r=30, t=50, b=50), template="plotly_white")


def _to_np(t):
    """Convert tensor or array to numpy."""
    if hasattr(t, "detach"):
        return t.detach().cpu().numpy()
    return np.asarray(t)


# ═══════════════════════════════════════════════════════════════════════════
# 1. Discretization  —  how Ā and B̄ change with Δ
# ═══════════════════════════════════════════════════════════════════════════

def plot_discretization(delta_values, A_vals, B_vals):
    """
    Two-panel: how Ā = exp(Δ·A) and B̄ vary as Δ (step size) sweeps.

    Args:
        delta_values : (D,) range of Δ to plot on x-axis
        A_vals       : (N,) diagonal A elements (negative for stability)
        B_vals       : (N,)

    Returns: go.Figure  (2 columns)
    """
    d = _to_np(delta_values)
    A = _to_np(A_vals)
    B = _to_np(B_vals)
    N = len(A)

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["Ā = exp(Δ · A)  (state memory)", "B̄ = (Ā − 1)/A · B  (input gain)"],
        horizontal_spacing=0.12,
    )

    colors = [f"hsl({int(220 + i * 140 / max(N - 1, 1))},70%,55%)" for i in range(N)]

    for i in range(N):
        # Ā_i(Δ) = exp(Δ · A_i)
        A_bar_i = np.exp(d * A[i])
        # B̄_i(Δ) = (Ā_i − 1) / A_i · B_i
        B_bar_i = (A_bar_i - 1.0) / (A[i] + 1e-8) * B[i]

        name = f"dim {i}"
        fig.add_trace(go.Scatter(
            x=d, y=A_bar_i, name=name, legendgroup=name,
            line=dict(color=colors[i], width=2),
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=d, y=B_bar_i, name=name, legendgroup=name,
            showlegend=False, line=dict(color=colors[i], width=2),
        ), row=1, col=2)

    fig.update_layout(
        height=320, title_text="ZOH Discretization",
        legend=dict(
            title="State dim", orientation="v",
            x=1.02, y=1.0, xanchor="left",
        ),
        **_LAYOUT,
    )
    fig.update_xaxes(title_text="Step size  Δ")
    fig.update_yaxes(title_text="Ā value", row=1, col=1)
    fig.update_yaxes(title_text="B̄ value", row=1, col=2)
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# 2. SSM Recurrence  —  3-row stacked layout
# ═══════════════════════════════════════════════════════════════════════════

def plot_ssm_recurrence(hidden_states, outputs, inputs, tokens):
    """
    Three-row figure: input signal / hidden-state heatmap / output signal.

    Args:
        hidden_states : (L, N)
        outputs       : (L,)
        inputs        : (L,)
        tokens        : list[str] of length L

    Returns: go.Figure
    """
    H  = _to_np(hidden_states)   # (L, N)
    y  = _to_np(outputs)
    x  = _to_np(inputs)
    L, N = H.shape

    fig = make_subplots(
        rows=3, cols=1,
        row_heights=[0.20, 0.55, 0.25],
        subplot_titles=["Input signal  x", "Hidden state  h  (rows = time steps, cols = state dims)",
                        "Output  y = C · h"],
        vertical_spacing=0.12,
    )

    # Row 1: input bar chart
    fig.add_trace(go.Bar(
        x=tokens, y=x,
        marker_color=C_INPUT,
        name="Input x",
    ), row=1, col=1)

    # Row 2: hidden-state heatmap [L × N]
    fig.add_trace(go.Heatmap(
        z=H,
        x=[f"dim {i}" for i in range(N)],
        y=tokens,
        colorscale="RdBu_r",
        colorbar=dict(thickness=10, x=1.02, len=0.5),
        zmid=0.0,
        name="Hidden h",
    ), row=2, col=1)

    # Row 3: output line
    fig.add_trace(go.Scatter(
        x=tokens, y=y,
        mode="lines+markers",
        line=dict(color=C_OUTPUT, width=2),
        marker=dict(size=7),
        name="Output y",
    ), row=3, col=1)
    fig.add_hline(y=0, line_dash="dot", line_color="#9CA3AF", row=3, col=1)

    fig.update_layout(
        height=max(480, L * 32 + 200),
        showlegend=False,
        **_LAYOUT,
    )
    fig.update_yaxes(autorange="reversed", row=2, col=1)
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# 3. Convolution Kernel  —  K[0..L-1]
# ═══════════════════════════════════════════════════════════════════════════

def plot_ssm_kernel(kernel, title="SSM Convolution Kernel K"):
    """
    Bar chart of K[k] = C · Ā^k · B̄  for k = 0, 1, ..., L-1.

    Args:
        kernel : (L,)
        title  : str

    Returns: go.Figure
    """
    K = _to_np(kernel)
    L = len(K)

    colors = [C_B if v >= 0 else C_GATE for v in K]

    fig = go.Figure(go.Bar(
        x=list(range(L)),
        y=K,
        marker_color=colors,
        name="K[k]",
    ))
    fig.add_hline(y=0, line_dash="dot", line_color="#9CA3AF")
    fig.update_layout(
        title=title,
        xaxis_title="Lag  k",
        yaxis_title="K[k]  =  C · Ā^k · B̄",
        height=280,
        **_LAYOUT,
    )
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# 4. Recurrence vs Convolution — equivalence proof
# ═══════════════════════════════════════════════════════════════════════════

def plot_recurrence_vs_convolution(rec_outputs, conv_outputs, tokens):
    """
    Overlay line chart showing that recurrence and convolution modes
    produce identical outputs for a time-invariant (LTI) SSM.

    Args:
        rec_outputs  : (L,) from ssm_recurrence
        conv_outputs : (L,) from ssm_convolution
        tokens       : list[str]

    Returns: go.Figure
    """
    r = _to_np(rec_outputs)
    c = _to_np(conv_outputs)

    max_err = float(np.max(np.abs(r - c)))

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=tokens, y=r,
        mode="lines+markers",
        name="Recurrence",
        line=dict(color=C_HIDDEN, width=3),
        marker=dict(size=8, symbol="circle"),
    ))
    fig.add_trace(go.Scatter(
        x=tokens, y=c,
        mode="lines+markers",
        name="Convolution",
        line=dict(color=C_C, width=2, dash="dash"),
        marker=dict(size=8, symbol="x"),
    ))
    fig.update_layout(
        title=f"Recurrence = Convolution  (max |diff| = {max_err:.2e})",
        xaxis_title="Token",
        yaxis_title="y",
        height=300,
        legend=dict(orientation="h", x=0, y=1.12),
        **_LAYOUT,
    )
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# 5. Selective Parameters  —  B, C, Δ per token (S6 vs S4)
# ═══════════════════════════════════════════════════════════════════════════

def plot_selective_params(B_seq, C_seq, delta_seq, tokens):
    """
    Three-panel view of input-dependent parameters in the S6 model.

    Unlike S4, these change at every time step — making the SSM time-varying.

    Args:
        B_seq     : (L, N)
        C_seq     : (L, N)
        delta_seq : (L,)
        tokens    : list[str]

    Returns: go.Figure
    """
    B  = _to_np(B_seq)     # (L, N)
    C  = _to_np(C_seq)     # (L, N)
    d  = _to_np(delta_seq) # (L,)
    L, N = B.shape

    fig = make_subplots(
        rows=3, cols=1,
        row_heights=[0.35, 0.35, 0.30],
        subplot_titles=[
            "B_t = W_B · x_t  (input projection — 0 for noise tokens)",
            "C_t = W_C · x_t  (output projection)",
            "Δ_t = softplus(W_Δ · x_t + bias)  (step size / memory gate)",
        ],
        vertical_spacing=0.14,
    )

    # B heatmap
    fig.add_trace(go.Heatmap(
        z=B, x=[f"dim {i}" for i in range(N)], y=tokens,
        colorscale="Greens", colorbar=dict(thickness=8, x=1.02, len=0.30, y=0.83),
        zmin=B.min(), zmax=max(abs(B).max(), 1e-6),
        name="B",
    ), row=1, col=1)

    # C heatmap
    fig.add_trace(go.Heatmap(
        z=C, x=[f"dim {i}" for i in range(N)], y=tokens,
        colorscale="YlOrBr", colorbar=dict(thickness=8, x=1.02, len=0.30, y=0.50),
        zmin=C.min(), zmax=max(abs(C).max(), 1e-6),
        name="C",
    ), row=2, col=1)

    # Delta bar chart
    colors = [C_DELTA] * L
    fig.add_trace(go.Bar(
        x=tokens, y=d,
        marker_color=colors,
        name="Δ",
    ), row=3, col=1)

    fig.update_layout(
        height=max(540, L * 28 + 180),
        showlegend=False,
        **_LAYOUT,
    )
    fig.update_yaxes(autorange="reversed", row=1, col=1)
    fig.update_yaxes(autorange="reversed", row=2, col=1)
    fig.update_yaxes(title_text="Δ value", row=3, col=1)
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# 6. S4 vs S6 hidden-state comparison
# ═══════════════════════════════════════════════════════════════════════════

def plot_s4_vs_s6_comparison(s4_hidden, s6_hidden, tokens):
    """
    Side-by-side heatmaps: LTI hidden state (time-uniform columns) vs.
    selective hidden state (columns vary per token).

    Args:
        s4_hidden : (L, N)
        s6_hidden : (L, N)
        tokens    : list[str]

    Returns: go.Figure
    """
    H4 = _to_np(s4_hidden)
    H6 = _to_np(s6_hidden)
    L, N = H4.shape
    dims = [f"dim {i}" for i in range(N)]

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["S4 (LTI) — uniform columns", "S6 (Selective) — varies per token"],
        horizontal_spacing=0.12,
    )

    shared_lim = max(abs(H4).max(), abs(H6).max(), 1e-6)

    for col, H, title in [(1, H4, "S4"), (2, H6, "S6")]:
        fig.add_trace(go.Heatmap(
            z=H, x=dims, y=tokens,
            colorscale="RdBu_r", zmid=0.0,
            zmin=-shared_lim, zmax=shared_lim,
            colorbar=dict(thickness=10, x=1.02 if col == 2 else 0.46,
                          len=0.8, title=title),
            name=title,
        ), row=1, col=col)

    fig.update_layout(
        height=max(320, L * 36 + 80),
        **_LAYOUT,
    )
    fig.update_yaxes(autorange="reversed")
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# 7. Selective Copying Demo
# ═══════════════════════════════════════════════════════════════════════════

def plot_selective_copying_demo(input_vals, s4_output, s6_output, relevant_mask, token_labels):
    """
    Three-row figure showing the selective copying task:
    - Row 1: input signal, coloured by relevance
    - Row 2: S4 output (smeared across all positions)
    - Row 3: S6 output (concentrated at relevant positions)

    Args:
        input_vals    : (L,)   signal values
        s4_output     : (L,)
        s6_output     : (L,)
        relevant_mask : (L,)   bool — True = relevant, False = noise
        token_labels  : list[str]

    Returns: go.Figure
    """
    x  = _to_np(input_vals)
    y4 = _to_np(s4_output)
    y6 = _to_np(s6_output)
    mask = np.asarray(relevant_mask, dtype=bool)
    L = len(x)

    fig = make_subplots(
        rows=3, cols=1,
        row_heights=[0.30, 0.35, 0.35],
        subplot_titles=[
            "Input  (green = relevant signal, grey = noise)",
            "S4 (LTI) output — responds to every token equally",
            "S6 (Selective) output — ignores noise, tracks signal",
        ],
        vertical_spacing=0.12,
    )

    # Row 1: coloured bars
    fig.add_trace(go.Bar(
        x=token_labels,
        y=x,
        marker_color=[C_SIGNAL if m else C_NOISE for m in mask],
        name="Input",
    ), row=1, col=1)

    # Row 2: S4 output
    fig.add_trace(go.Scatter(
        x=token_labels, y=y4,
        mode="lines+markers",
        line=dict(color=C_NOISE, width=2),
        marker=dict(size=7),
        name="S4 output",
    ), row=2, col=1)
    fig.add_hline(y=0, line_dash="dot", line_color="#CBD5E1", row=2, col=1)

    # Row 3: S6 output
    fig.add_trace(go.Scatter(
        x=token_labels, y=y6,
        mode="lines+markers",
        line=dict(color=C_SIGNAL, width=2),
        marker=dict(size=7),
        name="S6 output",
    ), row=3, col=1)
    fig.add_hline(y=0, line_dash="dot", line_color="#CBD5E1", row=3, col=1)

    fig.update_layout(
        height=460,
        showlegend=False,
        **_LAYOUT,
    )
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# 8. Gating Connection (Theorem 1)
# ═══════════════════════════════════════════════════════════════════════════

def plot_gating_connection(gates, hiddens, inputs, tokens):
    """
    Dual-axis chart: gate values g_t ∈ (0,1) and hidden state h_t.
    Shows Theorem 1: selective SSM ≡ gated RNN when N=1.

    Args:
        gates   : (L,) g_t
        hiddens : (L,) h_t
        inputs  : (L,) x_t
        tokens  : list[str]

    Returns: go.Figure
    """
    g = _to_np(gates)
    h = _to_np(hiddens)
    x = _to_np(inputs)
    L = len(g)

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    # Gate values on primary y
    fig.add_trace(go.Scatter(
        x=tokens, y=g,
        mode="lines+markers",
        name="Gate  g_t = σ(Linear(x_t))",
        line=dict(color=C_GATE, width=2, dash="dot"),
        marker=dict(size=8),
    ), secondary_y=False)

    # Horizontal reference lines for gate
    fig.add_hline(y=0.5, line_dash="dot", line_color="#CBD5E1",
                  annotation_text="g=0.5", annotation_position="bottom right",
                  secondary_y=False)

    # Hidden state on secondary y
    fig.add_trace(go.Scatter(
        x=tokens, y=h,
        mode="lines+markers",
        name="Hidden  h_t = (1−g)h_{t-1} + g·x_t",
        line=dict(color=C_HIDDEN, width=2),
        marker=dict(size=8),
    ), secondary_y=True)

    # Input as subtle background bars
    fig.add_trace(go.Bar(
        x=tokens, y=x,
        name="Input  x_t",
        marker_color=C_INPUT,
        opacity=0.25,
        yaxis="y",
    ), secondary_y=False)

    fig.update_layout(
        title="Theorem 1: Selective SSM ≡ Gated RNN  (N=1, A=−1, B=1)",
        height=320,
        legend=dict(orientation="h", x=0, y=1.14),
        barmode="overlay",
        **_LAYOUT,
    )
    fig.update_yaxes(title_text="Gate value  g_t  (0–1)", range=[0, 1.1], secondary_y=False)
    fig.update_yaxes(title_text="Hidden state  h_t", secondary_y=True)
    fig.update_xaxes(title_text="Token")
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# 9. Delta Effect — memory horizon heatmap
# ═══════════════════════════════════════════════════════════════════════════

def plot_delta_effect(A_vals, delta_range):
    """
    Heatmap showing how Ā = exp(Δ·A) changes for different Δ and A values.
    Rows = different Δ (step size), cols = different A values.

    Large Δ → Ā ≈ 0 → fast forgetting (short memory).
    Small Δ → Ā ≈ 1 → slow forgetting (long memory).

    Args:
        A_vals     : (N,) or list of A values to show on columns
        delta_range: (D,) range of Δ values

    Returns: go.Figure
    """
    A = _to_np(A_vals)
    d = _to_np(delta_range)

    # A_bar[i, j] = exp(d[i] * A[j])
    A_bar = np.exp(np.outer(d, A))   # (D, N)

    col_labels = [f"A={a:.1f}" for a in A]
    row_labels  = [f"Δ={v:.2f}" for v in d]

    fig = go.Figure(go.Heatmap(
        z=A_bar,
        x=col_labels,
        y=row_labels,
        colorscale="Blues",
        zmin=0, zmax=1,
        colorbar=dict(title="Ā value", thickness=12),
    ))
    fig.update_layout(
        title="Memory Retention  Ā = exp(Δ · A)   — Δ controls how fast state decays",
        xaxis_title="State transition A  (more negative = more decay)",
        yaxis_title="Step size  Δ",
        height=380,
        yaxis_autorange="reversed",
        **_LAYOUT,
    )
    fig.add_annotation(
        text="≈ 1: keep memory", xref="paper", yref="paper",
        x=0.01, y=0.97, showarrow=False,
        font=dict(color="#1E40AF", size=11),
    )
    fig.add_annotation(
        text="≈ 0: forget", xref="paper", yref="paper",
        x=0.01, y=0.03, showarrow=False,
        font=dict(color="#EF4444", size=11),
    )
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# 10. Mamba Block Architecture Diagram
# ═══════════════════════════════════════════════════════════════════════════

def plot_mamba_block_diagram():
    """
    Static Plotly shapes/annotations reproducing the Mamba block (Figure 2
    from the paper): Linear → Conv → SSM on main branch, with a SiLU gate.

    Returns: go.Figure
    """
    fig = go.Figure()

    # ── Box helper ──────────────────────────────────────────────────────────
    def box(x0, y0, x1, y1, color, label, label_y=None, text_size=13):
        fig.add_shape(type="rect", x0=x0, y0=y0, x1=x1, y1=y1,
                      fillcolor=color, line=dict(color="white", width=2),
                      opacity=0.85)
        fig.add_annotation(
            x=(x0 + x1) / 2, y=label_y if label_y else (y0 + y1) / 2,
            text=label, showarrow=False,
            font=dict(color="white", size=text_size, family="monospace"),
        )

    def arrow(x, y0, y1, color="#4B5563"):
        fig.add_shape(type="line", x0=x, y0=y0, x1=x, y1=y1,
                      line=dict(color=color, width=2))
        # arrowhead
        fig.add_annotation(x=x, y=y1, ax=x, ay=y0,
                           showarrow=True, arrowhead=2, arrowsize=1.2,
                           arrowcolor=color, arrowwidth=2)

    # ── Layout coordinates ───────────────────────────────────────────────
    # Input → two branches → merge → output
    # Main branch (left): Linear → Conv → σ / SSM → × → Add
    # Gate branch (right): Linear → SiLU → ×

    # Input block
    box(0.35, 9.5, 0.65, 10.0, "#374151", "Input  x", text_size=12)

    # Expand linear (spans input to both branches)
    box(0.15, 8.6, 0.85, 9.2, "#6366F1", "Linear  (expand D → 2ED)", text_size=11)

    # Main branch
    box(0.15, 7.5, 0.50, 8.0, C_INPUT, "Conv1d")
    box(0.15, 6.4, 0.50, 6.95, "#10B981", "SSM (S6)")

    # Gate branch
    box(0.55, 7.5, 0.85, 8.0, C_C, "SiLU  σ")

    # Multiply node
    box(0.30, 5.4, 0.70, 5.95, C_OUTPUT, "  ⊗  multiply")

    # Output linear
    box(0.30, 4.4, 0.70, 4.95, "#6366F1", "Linear  (project ED → D)")

    # Residual add
    box(0.30, 3.4, 0.70, 3.95, "#374151", "＋  residual  x")

    # Output block
    box(0.35, 2.5, 0.65, 3.0, "#374151", "Output", text_size=12)

    # ── Arrows ──────────────────────────────────────────────────────────────
    def vseg(x, y0, y1, color="#6B7280"):
        fig.add_shape(type="line", x0=x, y0=y0, x1=x, y1=y1,
                      line=dict(color=color, width=1.5))

    def hseg(x0, x1, y, color="#6B7280"):
        fig.add_shape(type="line", x0=x0, y0=y, x1=x1, y1=y,
                      line=dict(color=color, width=1.5))

    # Input → Expand
    vseg(0.5, 9.2, 9.5, "#9CA3AF")
    # Expand → split
    vseg(0.5, 8.0, 8.6, "#9CA3AF")
    hseg(0.325, 0.675, 8.0, "#9CA3AF")
    # Main branch
    vseg(0.325, 7.5, 8.0, "#9CA3AF")
    vseg(0.325, 6.95, 7.5, "#9CA3AF")
    vseg(0.325, 5.95, 6.4, "#9CA3AF")
    # Gate branch
    vseg(0.7, 7.5, 8.0, "#9CA3AF")
    vseg(0.7, 5.95, 7.5, "#9CA3AF")
    # Merge at multiply
    hseg(0.325, 0.675, 5.95, "#9CA3AF")
    # Multiply → output linear
    vseg(0.5, 4.95, 5.4, "#9CA3AF")
    # Output linear → residual
    vseg(0.5, 3.95, 4.4, "#9CA3AF")
    # Residual → output
    vseg(0.5, 3.0, 3.4, "#9CA3AF")

    fig.update_layout(
        xaxis=dict(visible=False, range=[0, 1]),
        yaxis=dict(visible=False, range=[2.2, 10.3]),
        height=560,
        title="Mamba Block Architecture",
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig

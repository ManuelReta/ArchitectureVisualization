"""
Mamba-3 visualisations — Plotly figures for pages/10_mamba3.py.

Color scheme (consistent with ssm_viz.py and ssd_viz.py):
    C_M2      = "#6366F1"   indigo  — Mamba-2 / real eigenvalues
    C_M3      = "#10B981"   green   — Mamba-3 / complex eigenvalues
    C_LAMBDA  = "#EC4899"   pink    — λ gate (trapezoidal weight)
    C_ERROR   = "#EF4444"   red     — discretization error
    C_HIDDEN  = "#3B82F6"   blue    — hidden state
    C_SISO    = "#8B5CF6"   purple  — SISO (rank-1)
    C_MIMO    = "#F59E0B"   amber   — MIMO (rank-R)
    C_TARGET  = "#22C55E"   green   — parity target
    C_PHASE   = "#06B6D4"   cyan    — cumulative phase
"""

import math
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch

# ── Colour constants ─────────────────────────────────────────────────────────
C_M2     = "#6366F1"
C_M3     = "#10B981"
C_LAMBDA = "#EC4899"
C_ERROR  = "#EF4444"
C_HIDDEN = "#3B82F6"
C_SISO   = "#8B5CF6"
C_MIMO   = "#F59E0B"
C_TARGET = "#22C55E"
C_PHASE  = "#06B6D4"
C_INPUT  = "#94A3B8"

_LAYOUT = dict(margin=dict(l=60, r=30, t=50, b=50), template="plotly_white")


def _np(t):
    if hasattr(t, "detach"):
        return t.detach().cpu().numpy()
    return np.asarray(t)


# ═══════════════════════════════════════════════════════════════════════════
# § ① Eigenvalue locus — Mamba-2 (real) vs Mamba-3 (complex)
# ═══════════════════════════════════════════════════════════════════════════

def plot_eigenvalue_locus(eigs_m2_real, eigs_m3_r, eigs_m3_i, tokens):
    """
    Scatter plot of per-step eigenvalues on the complex plane.

    Mamba-2: eigenvalues = exp(Δ_t · A_log) — all on positive real segment.
    Mamba-3: eigenvalues = a_t · exp(i·angle_t) — distributed inside unit disk.

    Args:
        eigs_m2_real : (L,)  Mamba-2 real eigenvalues (all in (0, 1))
        eigs_m3_r    : (L,)  Mamba-3 real parts
        eigs_m3_i    : (L,)  Mamba-3 imaginary parts
        tokens       : list[str]  (used for hover labels)

    Returns: go.Figure
    """
    m2 = _np(eigs_m2_real)
    r3 = _np(eigs_m3_r)
    i3 = _np(eigs_m3_i)

    # Unit circle
    theta_circle = np.linspace(0, 2 * math.pi, 200)
    ux = np.cos(theta_circle)
    uy = np.sin(theta_circle)

    fig = go.Figure()

    # Unit circle boundary
    fig.add_trace(go.Scatter(
        x=ux, y=uy,
        mode="lines",
        line=dict(color="#D1D5DB", width=1, dash="dot"),
        name="Unit circle",
        showlegend=False,
    ))

    # Real axis  reference
    fig.add_shape(type="line", x0=-1.1, x1=1.1, y0=0, y1=0,
                  line=dict(color="#E5E7EB", width=1))
    fig.add_shape(type="line", x0=0, x1=0, y0=-1.1, y1=1.1,
                  line=dict(color="#E5E7EB", width=1))

    # Mamba-2 eigenvalues (on real axis)
    fig.add_trace(go.Scatter(
        x=m2, y=np.zeros_like(m2),
        mode="markers",
        name="Mamba-2  (real axis)",
        marker=dict(color=C_M2, size=10, symbol="circle",
                    line=dict(color="white", width=1)),
        text=tokens,
        hovertemplate="%{text}<br>eigenvalue = %{x:.3f}<extra></extra>",
    ))

    # Mamba-3 eigenvalues (complex)
    fig.add_trace(go.Scatter(
        x=r3, y=i3,
        mode="markers",
        name="Mamba-3  (complex, inside unit disk)",
        marker=dict(color=C_M3, size=10, symbol="diamond",
                    line=dict(color="white", width=1)),
        text=tokens,
        hovertemplate="%{text}<br>Re=%{x:.3f}  Im=%{y:.3f}<extra></extra>",
    ))

    fig.update_layout(
        title="Eigenvalue locus  —  where step transitions land on the complex plane",
        xaxis_title="Real part",
        yaxis_title="Imaginary part",
        xaxis=dict(range=[-1.15, 1.15], scaleanchor="y"),
        yaxis=dict(range=[-1.15, 1.15]),
        height=380,
        legend=dict(orientation="h", x=0, y=1.14),
        **_LAYOUT,
    )
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# § ① Parity task output comparison
# ═══════════════════════════════════════════════════════════════════════════

def plot_parity_comparison(bits, targets, out_m2, out_m3, tokens):
    """
    Three rows: input bits / Mamba-2 output vs. target / Mamba-3 output vs. target.

    Args:
        bits    : list[int]
        targets : (L,)   parity labels {+1, -1}
        out_m2  : (L,)   Mamba-2 output
        out_m3  : (L,)   Mamba-3 output
        tokens  : list[str]  (bit labels like "b0", "b1", …)

    Returns: go.Figure
    """
    tgt = _np(targets)
    m2  = _np(out_m2)
    m3  = _np(out_m3)
    L = len(bits)

    fig = make_subplots(
        rows=3, cols=1,
        row_heights=[0.22, 0.39, 0.39],
        subplot_titles=[
            "Input bits  (1 = signal, 0 = noise)",
            "Mamba-2 output  (real eigenvalues — cannot track sign flip)",
            "Mamba-3 output  (complex eigenvalues — tracks parity ✓)",
        ],
        vertical_spacing=0.10,
    )

    # Row 1: input bits
    bit_colors = [C_TARGET if b else C_INPUT for b in bits]
    fig.add_trace(go.Bar(
        x=tokens, y=[1.0 if b else 0.1 for b in bits],
        marker_color=bit_colors, name="Input",
    ), row=1, col=1)

    # Row 2: Mamba-2 output + parity target
    fig.add_trace(go.Scatter(
        x=tokens, y=tgt,
        mode="lines+markers", name="Parity target",
        line=dict(color=C_TARGET, width=2, dash="dot"),
        marker=dict(size=7),
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=tokens, y=m2,
        mode="lines+markers", name="Mamba-2 output",
        line=dict(color=C_M2, width=2),
        marker=dict(size=7),
    ), row=2, col=1)

    # Row 3: Mamba-3 output + parity target
    fig.add_trace(go.Scatter(
        x=tokens, y=tgt,
        mode="lines+markers", name="Parity target",
        line=dict(color=C_TARGET, width=2, dash="dot"),
        marker=dict(size=7), showlegend=False,
    ), row=3, col=1)
    fig.add_trace(go.Scatter(
        x=tokens, y=m3,
        mode="lines+markers", name="Mamba-3 output",
        line=dict(color=C_M3, width=2),
        marker=dict(size=7),
    ), row=3, col=1)

    for row in [2, 3]:
        fig.add_hline(y=0, line_dash="dot", line_color="#D1D5DB", row=row, col=1)

    fig.update_layout(
        height=500,
        legend=dict(orientation="h", x=0, y=1.14),
        **_LAYOUT,
    )
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# § ③ Unit disk trajectory (step-through slider)
# ═══════════════════════════════════════════════════════════════════════════

def plot_unit_disk_trajectory(hidden_m2, hidden_m3, bits, step_idx: int):
    """
    2D trajectory of the first state pair (h[0], h[1]) on the complex plane,
    shown up to step `step_idx`.

    Mamba-2: trajectory stays near the real axis (no rotation mechanism).
    Mamba-3: trajectory circles the unit disk as '1' bits cause rotations.

    Args:
        hidden_m2 : (L, N)  Mamba-2 hidden states
        hidden_m3 : (L, N)  Mamba-3 hidden states
        bits      : list[int]
        step_idx  : int  — show trajectory up to and including this step

    Returns: go.Figure
    """
    h2 = _np(hidden_m2)
    h3 = _np(hidden_m3)
    idx = max(0, min(step_idx, len(bits) - 1))

    # Unit circle
    tc = np.linspace(0, 2 * math.pi, 200)

    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=["Mamba-2  (real eigenvalues)", "Mamba-3  (complex eigenvalues)"],
                        horizontal_spacing=0.10)

    for col, (h, color, name) in enumerate(
        [(h2, C_M2, "Mamba-2"), (h3, C_M3, "Mamba-3")], start=1
    ):
        # Unit circle
        fig.add_trace(go.Scatter(
            x=np.cos(tc), y=np.sin(tc),
            mode="lines", line=dict(color="#D1D5DB", width=1, dash="dot"),
            showlegend=False,
        ), row=1, col=col)
        # Axes
        for x0, y0, x1, y1 in [(-1.1, 0, 1.1, 0), (0, -1.1, 0, 1.1)]:
            fig.add_shape(type="line", x0=x0, y0=y0, x1=x1, y1=y1,
                          line=dict(color="#E5E7EB", width=1), row=1, col=col)

        # Trajectory up to current step
        traj_x = h[:idx + 1, 0]
        traj_y = h[:idx + 1, 1] if h.shape[1] > 1 else np.zeros(idx + 1)

        # Colour dots by bit value
        dot_colors = [C_TARGET if bits[i] else C_INPUT for i in range(idx + 1)]

        fig.add_trace(go.Scatter(
            x=traj_x, y=traj_y,
            mode="lines+markers",
            name=name,
            line=dict(color=color, width=1.5),
            marker=dict(color=dot_colors, size=9, line=dict(color="white", width=1)),
            showlegend=False,
        ), row=1, col=col)

        # Current position
        if idx < len(h):
            cur_y = h[idx, 1] if h.shape[1] > 1 else 0.0
            fig.add_trace(go.Scatter(
                x=[h[idx, 0]], y=[cur_y],
                mode="markers",
                marker=dict(color=color, size=14, symbol="star",
                            line=dict(color="white", width=2)),
                showlegend=False,
            ), row=1, col=col)

        fig.update_xaxes(range=[-1.3, 1.3], scaleanchor=f"y{col if col > 1 else ''}",
                         row=1, col=col)
        fig.update_yaxes(range=[-1.3, 1.3], row=1, col=col)

    fig.update_layout(
        title=f"Hidden state trajectory  (step {idx + 1}/{len(bits)})  —  green=bit-1, grey=bit-0",
        height=360,
        **_LAYOUT,
    )
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# § ③ Cumulative phase heatmap
# ═══════════════════════════════════════════════════════════════════════════

def plot_cumulative_phase(phi_seq, tokens):
    """
    Heatmap of the cumulative rotation phase φ_t[j] = Σ_{k≤t} Δ_k · θ_j · ReLU(x_k).

    Each row = one timestep, each column = one frequency channel pair.
    Analogous to sinusoidal PE but data-dependent: '1' bits drive phase forward;
    '0' bits leave it unchanged.

    Args:
        phi_seq : (L, N//2)
        tokens  : list[str]

    Returns: go.Figure
    """
    phi = _np(phi_seq)
    L, n_pairs = phi.shape

    fig = go.Figure(go.Heatmap(
        z=phi,
        x=[f"pair {j}" for j in range(n_pairs)],
        y=tokens,
        colorscale="Viridis",
        colorbar=dict(title="Phase (rad)", thickness=12),
    ))
    fig.update_layout(
        title="Cumulative rotation phase  φ_t[j] = Σ Δ_k · θ_j · x_k  (data-dependent positional encoding)",
        xaxis_title="Frequency channel pair  j",
        yaxis_title="Timestep  t",
        height=max(280, L * 36 + 80),
        yaxis_autorange="reversed",
        **_LAYOUT,
    )
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# § ④ Trapezoidal λ gate vs. discretization error
# ═══════════════════════════════════════════════════════════════════════════

def plot_lambda_vs_discretization_error(lambda_seq, error_seq, tokens):
    """
    Dual-axis chart:
      Primary y  : λ gate values (0=trapezoidal midpoint, 1=Mamba-2 Euler)
      Secondary y: per-step relative error ||h_trap − h_euler|| / ||h_euler||

    Where λ≈1 (Euler limit), error collapses to zero.
    Where λ≪1 (trapezoidal midpoint), error is largest.

    Args:
        lambda_seq : (L,)  λ_t ∈ (0, 1)
        error_seq  : (L,)  relative error
        tokens     : list[str]

    Returns: go.Figure
    """
    lam = _np(lambda_seq)
    err = _np(error_seq)

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    # λ on primary axis
    fig.add_trace(go.Scatter(
        x=tokens, y=lam,
        mode="lines+markers",
        name="λ gate  (1 = Euler/Mamba-2 limit)",
        line=dict(color=C_LAMBDA, width=2, dash="dot"),
        marker=dict(size=8),
    ), secondary_y=False)

    fig.add_hline(y=0.5, line_dash="dot", line_color="#D1D5DB",
                  annotation_text="λ=0.5  classical trapezoid",
                  annotation_position="bottom right",
                  secondary_y=False)
    fig.add_hline(y=1.0, line_dash="dot", line_color="#E5E7EB",
                  annotation_text="λ=1  Mamba-2 Euler (β=0)",
                  annotation_position="top right",
                  secondary_y=False)

    # Error on secondary axis
    fig.add_trace(go.Scatter(
        x=tokens, y=err,
        mode="lines+markers",
        name="Relative error  ||h_trap − h_euler|| / ||h_euler||",
        line=dict(color=C_ERROR, width=2),
        marker=dict(size=8),
    ), secondary_y=True)

    fig.update_layout(
        title="Trapezoidal vs. Euler: λ gate controls the blend",
        legend=dict(orientation="h", x=0, y=1.14),
        height=310,
        barmode="overlay",
        **_LAYOUT,
    )
    fig.update_yaxes(title_text="λ_t  (gate value)", range=[0, 1.1], secondary_y=False)
    fig.update_yaxes(title_text="Relative error", secondary_y=True)
    fig.update_xaxes(title_text="Token")
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# § ⑤ SISO vs. MIMO hidden state comparison
# ═══════════════════════════════════════════════════════════════════════════

def plot_mimo_vs_siso_state(H_siso, H_mimo, step_idx: int = -1):
    """
    Side-by-side (N × P) heatmaps of the state matrix H at a given timestep.

    SISO (rank-1 outer product): state tends to look low-rank (column-like structure)
    MIMO (rank-R matmul):        state fills more of the N × P matrix

    Args:
        H_siso   : (L, N, P)  or (N, P)
        H_mimo   : (L, N, P)  or (N, P)
        step_idx : int  — which step to show (-1 = final)

    Returns: go.Figure
    """
    def _pick(H):
        h = _np(H)
        if h.ndim == 3:
            return h[step_idx]
        return h

    hs = _pick(H_siso)   # (N, P)
    hm = _pick(H_mimo)   # (N, P)
    N, P = hs.shape

    abs_max = max(np.abs(hs).max(), np.abs(hm).max(), 1e-6)

    # Nuclear norm (sum of singular values) as a rank proxy
    def _nuclear(h):
        try:
            return float(np.linalg.svd(h, compute_uv=False).sum())
        except Exception:
            return float("nan")

    nuc_s = _nuclear(hs)
    nuc_m = _nuclear(hm)

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=[
            f"SISO  (rank-1 updates)  nuclear norm={nuc_s:.2f}",
            f"MIMO  (rank-{2} updates)  nuclear norm={nuc_m:.2f}",
        ],
        horizontal_spacing=0.12,
    )

    dim_n = [f"n{i}" for i in range(N)]
    dim_p = [f"p{i}" for i in range(P)]

    for col, H, title in [(1, hs, "SISO"), (2, hm, "MIMO")]:
        fig.add_trace(go.Heatmap(
            z=H, x=dim_p, y=dim_n,
            colorscale="RdBu_r", zmid=0.0,
            zmin=-abs_max, zmax=abs_max,
            colorbar=dict(thickness=10, x=1.02 if col == 2 else 0.44,
                          len=0.8, title=title),
            name=title,
        ), row=1, col=col)

    fig.update_layout(
        height=260,
        **_LAYOUT,
    )
    fig.update_yaxes(autorange="reversed")
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# § ② Pareto frontier (hardcoded from Mamba-3 paper trends)
# ═══════════════════════════════════════════════════════════════════════════

def plot_pareto_frontier():
    """
    Line chart showing perplexity vs. state size for Mamba-2, Mamba-3 SISO,
    and Mamba-3 MIMO.

    Values are illustrative of the trends reported in the Mamba-3 paper
    (arXiv:2603.15569, Figure 3). The key result — Mamba-3 N=64 matches
    Mamba-2 N=128 at 2× faster decode — is annotated explicitly.

    Returns: go.Figure
    """
    d_state = [16, 32, 64, 128]

    # Approximate perplexity trends from paper (360M-scale, lower=better)
    ppl_m2    = [14.8, 13.4, 12.9, 12.6]
    ppl_m3_s  = [13.6, 12.5, 11.9, 11.6]
    ppl_m3_m  = [12.2, 11.6, 11.3, 11.1]

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=d_state, y=ppl_m2,
        mode="lines+markers",
        name="Mamba-2",
        line=dict(color=C_M2, width=2),
        marker=dict(size=9),
    ))
    fig.add_trace(go.Scatter(
        x=d_state, y=ppl_m3_s,
        mode="lines+markers",
        name="Mamba-3 SISO",
        line=dict(color=C_M3, width=2),
        marker=dict(size=9),
    ))
    fig.add_trace(go.Scatter(
        x=d_state, y=ppl_m3_m,
        mode="lines+markers",
        name="Mamba-3 MIMO",
        line=dict(color=C_MIMO, width=2),
        marker=dict(size=9),
    ))

    # Crossover annotation: Mamba-3 N=64 vs Mamba-2 N=128
    fig.add_annotation(
        x=64, y=ppl_m3_s[2],
        text="Mamba-3 N=64<br>< Mamba-2 N=128<br>(2× faster decode)",
        showarrow=True, arrowhead=2,
        ax=30, ay=-40,
        font=dict(color="#065F46", size=10),
        bordercolor="#065F46", bgcolor="rgba(220,252,231,0.9)",
    )
    # Vertical line at N=64 for Mamba-2 reference
    fig.add_shape(
        type="line", x0=128, x1=128, y0=11.0, y1=12.6,
        line=dict(color="#9CA3AF", width=1, dash="dot"),
    )
    fig.add_annotation(
        x=128, y=13.0, text="Mamba-2 N=128 baseline",
        showarrow=False, font=dict(size=9, color="#6B7280"),
    )

    fig.update_layout(
        title="Pareto frontier: perplexity vs. state size  (lower-left = better)<br>"
              "<sub>Illustrative of trends from Mamba-3 paper Fig. 3 — arXiv:2603.15569</sub>",
        xaxis_title="State size  d_state",
        yaxis_title="Perplexity  (lower = better)",
        xaxis=dict(tickvals=d_state),
        height=320,
        legend=dict(orientation="h", x=0, y=1.14),
        **_LAYOUT,
    )
    return fig

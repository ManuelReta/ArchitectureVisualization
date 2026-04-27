"""
Layer-stacking visualisations:
  - PCA scatter subplots per layer depth
  - L2 norm evolution across layers
  - CKA similarity matrix between layers
  - Mean representation change (delta) chart
  - Residual stream view for a single token
"""

import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA


# ── PCA per layer ────────────────────────────────────────────────────────────

def plot_pca_per_layer(hidden_states, tokens, max_layers: int = 7):
    """
    Grid of 2D PCA scatter plots — one subplot per layer.

    hidden_states: list or array [n_layers, seq_len, d_model]
    tokens       : list[str] length = seq_len
    """
    hs = [np.array(h) for h in hidden_states]
    n = min(len(hs), max_layers)
    n_cols = min(4, n)
    n_rows = (n + n_cols - 1) // n_cols

    layer_names = ["Embeddings"] + [f"Layer {i}" for i in range(1, n)]
    fig = make_subplots(
        rows=n_rows, cols=n_cols,
        subplot_titles=layer_names[:n],
        horizontal_spacing=0.04,
        vertical_spacing=0.12,
    )

    for i in range(n):
        row = i // n_cols + 1
        col = i % n_cols + 1
        data = hs[i]  # [seq_len, d_model]

        if data.shape[0] < 2:
            continue

        n_comps = min(2, data.shape[0])
        pca = PCA(n_components=n_comps)
        c = pca.fit_transform(data)
        if c.shape[1] == 1:
            c = np.hstack([c, np.zeros((c.shape[0], 1))])

        colors = list(range(len(tokens)))
        fig.add_trace(go.Scatter(
            x=c[:, 0].tolist(),
            y=c[:, 1].tolist(),
            mode="markers+text",
            text=tokens,
            textposition="top center",
            textfont=dict(size=9),
            marker=dict(size=10, color=colors, colorscale="Viridis"),
            showlegend=False,
        ), row=row, col=col)

        # Light variance annotation
        # Plotly subplot domain refs: first subplot is 'x domain', rest are 'x2 domain' etc.
        ev = pca.explained_variance_ratio_
        x_ref = "x domain" if i == 0 else f"x{i + 1} domain"
        y_ref = "y domain" if i == 0 else f"y{i + 1} domain"
        fig.add_annotation(
            x=0.5, y=0,
            xref=x_ref, yref=y_ref,
            text=f"PC1={ev[0]:.0%}",
            showarrow=False, font=dict(size=8, color="gray"),
            xanchor="center",
        )

    fig.update_layout(
        title="Token Representations at Each Layer (2D PCA)  —  watch tokens separate",
        height=300 * n_rows,
        margin=dict(l=40, r=30, t=70, b=40),
    )
    return fig


# ── L2 norm evolution ────────────────────────────────────────────────────────

def plot_l2_norm_evolution(hidden_states, tokens):
    """
    Line chart: L2 norm ||h_i(layer)|| for every token across all layers.
    A rising norm means the encoder is actively modifying the representation.
    """
    hs = [np.array(h) for h in hidden_states]
    n_layers = len(hs)
    layer_names = ["Embed"] + [f"L{i}" for i in range(1, n_layers)]

    fig = go.Figure()
    for tok_idx, token in enumerate(tokens):
        norms = [float(np.linalg.norm(hs[l][tok_idx])) for l in range(n_layers)]
        fig.add_trace(go.Scatter(
            x=layer_names,
            y=norms,
            mode="lines+markers",
            name=token,
            line=dict(width=2),
            marker=dict(size=7),
        ))

    fig.update_layout(
        title="L2 Norm of Token Representations Across Layers",
        xaxis_title="Layer",
        yaxis_title="||hᵢ||₂  (representation magnitude)",
        height=400,
        margin=dict(l=55, r=30, t=55, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


# ── CKA similarity between layers ───────────────────────────────────────────

def _linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Centered Kernel Alignment between two [n, d] representation matrices."""
    def center(K):
        n = K.shape[0]
        H = np.eye(n) - np.ones((n, n)) / n
        return H @ K @ H

    KX = center(X @ X.T)
    KY = center(Y @ Y.T)
    num   = np.trace(KX @ KY)
    denom = np.sqrt(np.trace(KX @ KX) * np.trace(KY @ KY))
    return float(num / denom) if denom > 1e-10 else 0.0


def plot_cka_matrix(hidden_states):
    """
    CKA similarity matrix [n_layers × n_layers].
    1.0 = identical representational geometry; low values = very different.
    Helps identify where transformations are largest.
    """
    hs = [np.array(h) for h in hidden_states]
    n = len(hs)
    mat = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            mat[i, j] = _linear_cka(hs[i], hs[j])

    layer_names = ["Embed"] + [f"L{i}" for i in range(1, n)]
    text_annot = [[f"{v:.2f}" for v in row] for row in mat]

    fig = go.Figure(go.Heatmap(
        z=mat,
        x=layer_names, y=layer_names,
        colorscale="Blues", zmin=0, zmax=1,
        text=text_annot, texttemplate="%{text}",
        colorbar=dict(title="CKA", thickness=12),
    ))
    fig.update_layout(
        title=(
            "CKA Similarity Between Layers  (1.0 = same geometry, 0 = unrelated)\n"
            "Cells near 1.0 on consecutive layers = small transformation"
        ),
        height=420,
        yaxis_autorange="reversed",
        margin=dict(l=60, r=30, t=70, b=60),
    )
    return fig


# ── Representation delta ─────────────────────────────────────────────────────

def plot_representation_delta(hidden_states, tokens):
    """
    Bar chart: mean L2 distance between consecutive layer representations.
    High bar = 'this layer changed representations a lot'.
    """
    hs = [np.array(h) for h in hidden_states]
    n = len(hs)
    if n < 2:
        return go.Figure()

    layer_names = ["Embed"] + [f"L{i}" for i in range(1, n)]
    deltas = []
    transition_labels = []
    for i in range(1, n):
        d = float(np.mean([
            np.linalg.norm(hs[i][t] - hs[i - 1][t]) for t in range(len(tokens))
        ]))
        deltas.append(d)
        transition_labels.append(f"{layer_names[i-1]} → {layer_names[i]}")

    max_d = max(deltas)
    bar_colors = [
        f"rgba(139,92,246,{0.4 + 0.6 * d / max_d})" for d in deltas
    ]

    fig = go.Figure(go.Bar(
        x=transition_labels,
        y=deltas,
        marker_color=bar_colors,
        text=[f"{d:.2f}" for d in deltas],
        textposition="outside",
    ))
    fig.update_layout(
        title="Mean Representation Change Between Consecutive Layers  (↑ = more transformation)",
        xaxis_title="Layer transition",
        yaxis_title="Mean L2 distance",
        height=360,
        margin=dict(l=50, r=30, t=60, b=80),
    )
    return fig


# ── Residual stream for one token ────────────────────────────────────────────

def plot_residual_stream_token(hidden_states, tokens, token_idx: int, n_dims: int = 32):
    """
    Show how a single token's representation evolves layer-by-layer.
    Stacked bar chart: the value at each dimension per layer (first n_dims).
    """
    hs = [np.array(h) for h in hidden_states]
    n_layers = len(hs)
    layer_names = ["Embed"] + [f"L{i}" for i in range(1, n_layers)]
    token_name = tokens[token_idx] if token_idx < len(tokens) else f"tok{token_idx}"

    dims = [f"d{i}" for i in range(n_dims)]
    layers_data = [hs[l][token_idx, :n_dims] for l in range(n_layers)]

    fig = go.Figure()
    for l_idx, (layer_name, vals) in enumerate(zip(layer_names, layers_data)):
        fig.add_trace(go.Scatter(
            x=dims,
            y=vals.tolist(),
            mode="lines",
            name=layer_name,
            line=dict(width=1.5),
            opacity=0.4 + 0.6 * l_idx / max(n_layers - 1, 1),
        ))

    fig.update_layout(
        title=f"Residual stream for token  '{token_name}'  (first {n_dims} dims)",
        xaxis_title="Dimension",
        yaxis_title="Activation value",
        height=420,
        margin=dict(l=55, r=30, t=60, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig

"""
Embedding-related Plotly visualisations:
  - Token embedding matrix heatmap
  - Sinusoidal positional encoding
  - Combined embedding decomposition
  - Cosine similarity matrix
  - 2D PCA scatter
  - Time-series bucketing
"""

import math
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity


# ── Token embedding heatmap ──────────────────────────────────────────────────

def plot_embedding_matrix(embed_matrix, labels, highlight_idx=None, max_dims=64):
    """
    Heatmap of [n_tokens × max_dims] embedding rows.
    Optional highlighted row (red border) for the selected token.
    """
    mat = np.array(embed_matrix[:, :max_dims])

    fig = go.Figure(go.Heatmap(
        z=mat,
        y=labels,
        x=[f"d{i}" for i in range(mat.shape[1])],
        colorscale="RdBu_r",
        zmid=0,
        colorbar=dict(title="value", thickness=12),
    ))

    if highlight_idx is not None and 0 <= highlight_idx < len(labels):
        fig.add_shape(
            type="rect",
            x0=-0.5, x1=mat.shape[1] - 0.5,
            y0=highlight_idx - 0.5, y1=highlight_idx + 0.5,
            line=dict(color="#EF4444", width=3),
        )
        # Annotation showing the highlighted token
        fig.add_annotation(
            x=mat.shape[1] - 1, y=highlight_idx,
            text=f"← {labels[highlight_idx]}",
            xanchor="left", showarrow=False,
            font=dict(color="#EF4444", size=11),
        )

    fig.update_layout(
        title=f"Token Embedding Matrix  (first {mat.shape[1]} of {embed_matrix.shape[1]} dims shown)",
        height=max(300, len(labels) * 36 + 80),
        yaxis_autorange="reversed",
        margin=dict(l=60, r=80, t=55, b=40),
    )
    return fig


# ── Positional encoding ──────────────────────────────────────────────────────

def plot_positional_encoding(seq_len: int = 20, d_model: int = 64):
    """
    Two-panel chart:
      Left  — PE matrix heatmap (position × dimension)
      Right — wave curves for selected individual dimensions
    """
    pe = np.zeros((seq_len, d_model))
    for pos in range(seq_len):
        for i in range(0, d_model, 2):
            angle = pos / (10000 ** (i / d_model))
            pe[pos, i] = math.sin(angle)
            if i + 1 < d_model:
                pe[pos, i + 1] = math.cos(angle)

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=[
            "PE matrix  (position × dimension)",
            "Sinusoid waves for selected dims",
        ],
        column_widths=[0.55, 0.45],
    )

    fig.add_trace(go.Heatmap(
        z=pe,
        x=[f"d{i}" for i in range(d_model)],
        y=[f"pos {p}" for p in range(seq_len)],
        colorscale="RdBu_r", zmid=0,
        colorbar=dict(x=0.47, thickness=10, len=0.9),
        showscale=True,
    ), row=1, col=1)

    colors_dims = ["#3B82F6", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6"]
    sample_dims = [d for d in [0, 2, 4, 8, 16] if d < d_model]
    for color, dim in zip(colors_dims, sample_dims):
        fig.add_trace(go.Scatter(
            x=list(range(seq_len)),
            y=pe[:, dim].tolist(),
            mode="lines+markers",
            name=f"dim {dim}",
            line=dict(color=color, width=2),
            marker=dict(size=5),
        ), row=1, col=2)

    fig.update_layout(
        title="Sinusoidal Positional Encoding  (standard approach — not used by T5)",
        height=370,
        margin=dict(l=50, r=30, t=60, b=40),
        legend=dict(x=0.58, y=0.95),
    )
    fig.update_xaxes(title_text="dimension", row=1, col=1)
    fig.update_yaxes(title_text="position", row=1, col=1)
    fig.update_xaxes(title_text="position", row=1, col=2)
    fig.update_yaxes(title_text="value", row=1, col=2)
    return fig


# ── Combined embedding decomposition ─────────────────────────────────────────

def plot_combined_embedding(token_vec, pos_vec, combined_vec, token_label, n_dims=48):
    """
    Three stacked bar charts: token embedding + PE = combined.
    Shows how the two signals 'add' together.
    """
    dims = list(range(n_dims))
    tv = np.array(token_vec[:n_dims])
    pv = np.array(pos_vec[:n_dims])
    cv = np.array(combined_vec[:n_dims])

    fig = make_subplots(
        rows=3, cols=1,
        subplot_titles=[
            f"Token embedding  '{token_label}'",
            "Positional encoding for this position",
            "Combined  (token + positional) → input to encoder",
        ],
        shared_xaxes=True,
        vertical_spacing=0.1,
    )
    pairs = [
        (tv, "#3B82F6"),
        (pv, "#10B981"),
        (cv, "#8B5CF6"),
    ]
    for row, (vals, color) in enumerate(pairs, 1):
        fig.add_trace(go.Bar(
            x=dims, y=vals.tolist(),
            marker_color=color, showlegend=False,
        ), row=row, col=1)

    fig.update_layout(
        height=600,
        title=f"Embedding decomposition for  '{token_label}'  (first {n_dims} dims)",
        margin=dict(l=50, r=30, t=60, b=40),
    )
    fig.update_xaxes(title_text="dimension index", row=3, col=1)
    return fig


# ── Cosine similarity matrix ─────────────────────────────────────────────────

def plot_cosine_similarity_matrix(vectors, labels):
    """Plotly heatmap of pairwise cosine similarities."""
    mat = cosine_similarity(np.array(vectors))
    text_annot = [[f"{v:.2f}" for v in row] for row in mat]

    fig = go.Figure(go.Heatmap(
        z=mat,
        x=labels, y=labels,
        colorscale="RdBu", zmid=0, zmin=-1, zmax=1,
        text=text_annot, texttemplate="%{text}",
        colorbar=dict(title="cosine sim", thickness=12),
    ))
    fig.update_layout(
        title="Cosine Similarity Between Token Embeddings",
        height=max(350, len(labels) * 50 + 100),
        yaxis_autorange="reversed",
        margin=dict(l=60, r=30, t=55, b=60),
    )
    return fig


# ── 2D PCA scatter ───────────────────────────────────────────────────────────

def plot_pca_embeddings(vectors, labels, title="Token Embeddings in 2D  (PCA)"):
    """2D PCA scatter of token embedding vectors."""
    arr = np.array(vectors)
    if arr.shape[0] < 2:
        return go.Figure()

    n_comps = min(2, arr.shape[0])
    pca = PCA(n_components=n_comps)
    coords = pca.fit_transform(arr)

    if coords.shape[1] == 1:
        coords = np.hstack([coords, np.zeros((len(coords), 1))])
        ev = [pca.explained_variance_ratio_[0], 0.0]
    else:
        ev = pca.explained_variance_ratio_

    fig = go.Figure(go.Scatter(
        x=coords[:, 0].tolist(),
        y=coords[:, 1].tolist(),
        mode="markers+text",
        text=labels,
        textposition="top center",
        marker=dict(size=12, color=list(range(len(labels))), colorscale="Viridis"),
    ))
    fig.update_layout(
        title=title,
        xaxis_title=f"PC1  ({ev[0]:.1%} variance)",
        yaxis_title=f"PC2  ({ev[1]:.1%} variance)",
        height=420,
        margin=dict(l=50, r=30, t=55, b=50),
    )
    return fig


# ── Time-series bucketing ────────────────────────────────────────────────────

def plot_timeseries_bucketing(values, bins, bucket_ids, bucket_centers):
    """
    Two-panel figure:
      Top    — original signal overlaid with bucket boundaries and reconstructed signal
      Bottom — bar chart of bucket (token) IDs
    """
    vals = list(values)
    n = len(vals)
    bids = list(bucket_ids)
    reconstructed = [float(bucket_centers[b]) for b in bids]

    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=[
            "Original values vs bucket boundaries  (orange dashed = reconstructed)",
            "Bucketized token ID at each time step",
        ],
        vertical_spacing=0.15,
        row_heights=[0.6, 0.4],
    )

    # Original
    fig.add_trace(go.Scatter(
        x=list(range(n)), y=vals,
        mode="lines+markers", name="Original",
        line=dict(color="#3B82F6", width=2),
        marker=dict(size=7),
    ), row=1, col=1)

    # Reconstructed
    fig.add_trace(go.Scatter(
        x=list(range(n)), y=reconstructed,
        mode="lines+markers", name="Reconstructed",
        line=dict(color="#F59E0B", width=2, dash="dash"),
        marker=dict(size=7, symbol="diamond"),
    ), row=1, col=1)

    # Horizontal bucket boundary lines (subsample to avoid clutter)
    step = max(1, len(bins) // 20)
    for b in bins[::step]:
        fig.add_hline(y=float(b), line=dict(color="rgba(107,114,128,0.3)", width=1),
                      row=1, col=1)

    # Token ID bars
    fig.add_trace(go.Bar(
        x=list(range(n)), y=bids,
        name="Bucket ID (= token ID)",
        marker_color="#8B5CF6",
        text=bids, textposition="outside",
    ), row=2, col=1)

    fig.update_layout(
        title="Time Series → Bucketized Tokens",
        height=540,
        margin=dict(l=50, r=30, t=60, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    fig.update_xaxes(title_text="time step", row=2, col=1)
    fig.update_yaxes(title_text="bucket ID", row=2, col=1)
    return fig

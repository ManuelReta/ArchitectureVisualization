"""
Attention-related Plotly visualisations.

All functions return a go.Figure so pages can call st.plotly_chart(fig, ...).
"""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Consistent colour scheme ─────────────────────────────────────────────────
C_Q       = "#3B82F6"   # blue
C_K       = "#10B981"   # green
C_V       = "#F59E0B"   # amber
C_SCORES  = "#8B5CF6"   # purple
C_ATTN    = "#EC4899"   # pink
C_OUTPUT  = "#06B6D4"   # cyan


# ── Generic helpers ───────────────────────────────────────────────────────────

def _heatmap(z, x_labels, y_labels, title, colorscale="RdBu_r",
             zmid=0.0, zmin=None, zmax=None, height=380):
    kw = dict(zmid=zmid)
    if zmin is not None:
        kw["zmin"] = zmin
    if zmax is not None:
        kw["zmax"] = zmax
    fig = go.Figure(go.Heatmap(
        z=z, x=x_labels, y=y_labels,
        colorscale=colorscale,
        colorbar=dict(thickness=12),
        **kw,
    ))
    fig.update_layout(
        title=title,
        yaxis_autorange="reversed",
        height=height,
        margin=dict(l=50, r=30, t=50, b=50),
    )
    return fig


# ── Attention weight heatmap ─────────────────────────────────────────────────

def plot_attention_heatmap(attn_weights, tokens, title="Attention Weights",
                           height=380):
    """Single-head attention heatmap [seq_q × seq_k]."""
    z = attn_weights.detach().numpy() if hasattr(attn_weights, "detach") else np.array(attn_weights)
    fig = _heatmap(z, tokens, tokens, title,
                   colorscale="Blues", zmid=None, zmin=0, zmax=1, height=height)
    fig.update_layout(
        xaxis_title="Key Token  (attended to)",
        yaxis_title="Query Token  (attending from)",
    )
    return fig


# ── Step-by-step attention visualisation ─────────────────────────────────────

STEP_META = [
    {
        "title": "Step 1 — Linear Projections → Q, K, V",
        "formula": r"Q = XW_Q^\top,\quad K = XW_K^\top,\quad V = XW_V^\top",
        "explanation": (
            "Each input token **x** is independently projected into three different "
            "vector spaces via learned weight matrices **W_Q**, **W_K**, **W_V**.\n\n"
            "- **Q (Query)** — *'What am I looking for?'*\n"
            "- **K (Key)**   — *'What can I offer to others?'*\n"
            "- **V (Value)** — *'What do I actually contain?'*\n\n"
            "These projections let every token ask a question AND answer one simultaneously."
        ),
    },
    {
        "title": "Step 2 — Raw Scores: QKᵀ",
        "formula": r"\text{scores} = QK^\top \quad\in\mathbb{R}^{L\times L}",
        "explanation": (
            "The dot-product between every query and every key is computed in parallel.\n\n"
            "High score → the query 'resonates' with that key.\n\n"
            "This is an **L × L** matrix (L = sequence length) — every token attends "
            "to every other token *at once*, unlike an RNN which processes left-to-right."
        ),
    },
    {
        "title": "Step 3 — Scale by √d_k",
        "formula": r"\text{scaled} = \frac{QK^\top}{\sqrt{d_k}}",
        "explanation": (
            "Without scaling, dot products grow large as **d_k** increases "
            "(variance = d_k for unit-normal Q/K).\n\n"
            "Large values push softmax into its **saturation region** where "
            "gradients vanish almost completely.\n\n"
            "Dividing by **√d_k** keeps variance ≈ 1 regardless of dimension."
        ),
    },
    {
        "title": "Step 4 — Softmax → Attention Distribution",
        "formula": r"\alpha = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)",
        "explanation": (
            "Softmax is applied **row-wise** so each query's scores sum to 1.0.\n\n"
            "The result is a **probability distribution over positions** — "
            "each query redistributes attention mass across the entire sequence.\n\n"
            "High values (→ red) mean 'pay a lot of attention to this position'."
        ),
    },
    {
        "title": "Step 5 — Weighted Sum with V → Output",
        "formula": r"\text{Output} = \alpha V = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V",
        "explanation": (
            "The attention weights **α** are used to form a **weighted average** "
            "of all value vectors.\n\n"
            "Each output token is a mixture of the values of every token it attended to.\n\n"
            "This is how a token *gathers information from distant positions* in a single step."
        ),
    },
]


def plot_step_visualization(step_idx: int, step_data: dict, tokens: list) -> go.Figure:
    """Return the appropriate Plotly figure for each of the 5 attention steps."""
    def to_np(t):
        return t.detach().numpy() if hasattr(t, "detach") else np.array(t)

    if step_idx == 0:
        # Show Q, K, V side-by-side
        fig = make_subplots(
            rows=1, cols=3,
            subplot_titles=["Q  (queries)", "K  (keys)", "V  (values)"],
            horizontal_spacing=0.04,
        )
        for col, (key, cs) in enumerate(zip(["Q", "K", "V"],
                                             ["Blues", "Greens", "Oranges"]), 1):
            mat = to_np(step_data[key])
            fig.add_trace(go.Heatmap(
                z=mat,
                y=tokens,
                colorscale=cs,
                showscale=False,
                zmid=0,
            ), row=1, col=col)
        fig.update_layout(
            title="Q, K, V matrices  [seq × d_kv]",
            height=max(320, 40 * len(tokens) + 80),
            margin=dict(l=50, r=30, t=60, b=40),
        )
        for ax in ["xaxis", "xaxis2", "xaxis3"]:
            fig.update_layout({ax: {"title": "dimension"}})
        fig.update_layout(yaxis={"title": "token"})
        return fig

    elif step_idx == 1:
        return _heatmap(
            to_np(step_data["raw_scores"]), tokens, tokens,
            "Raw Scores  QKᵀ  [seq × seq]",
            colorscale="RdBu_r", zmid=0,
        )

    elif step_idx == 2:
        scale = step_data["scale"]
        return _heatmap(
            to_np(step_data["scaled_scores"]), tokens, tokens,
            f"Scaled Scores  QKᵀ / √{scale:.0f}  [seq × seq]",
            colorscale="RdBu_r", zmid=0,
        )

    elif step_idx == 3:
        fig = _heatmap(
            to_np(step_data["attn_weights"]), tokens, tokens,
            "Attention Weights  α  [seq × seq]  (rows sum to 1.0)",
            colorscale="Blues", zmin=0, zmax=1,
        )
        fig.update_layout(
            xaxis_title="Key Token  (attended to)",
            yaxis_title="Query Token  (attending from)",
        )
        return fig

    elif step_idx == 4:
        out = to_np(step_data["output"])
        dim_labels = [f"d{i}" for i in range(out.shape[1])]
        return _heatmap(
            out, dim_labels, tokens,
            "Output  α·V  [seq × d_kv]",
            colorscale="Teal", zmid=0,
        )

    return go.Figure()


# ── Multi-head grid ───────────────────────────────────────────────────────────

def plot_all_heads(all_head_attn: list, tokens: list) -> go.Figure:
    """
    Grid of attention heatmaps, one subplot per head.
    all_head_attn: list of n_heads arrays, each [seq, seq]
    """
    n_heads = len(all_head_attn)
    n_cols = 4
    n_rows = (n_heads + n_cols - 1) // n_cols

    fig = make_subplots(
        rows=n_rows, cols=n_cols,
        subplot_titles=[f"Head {h + 1}" for h in range(n_heads)],
        shared_xaxes=True, shared_yaxes=True,
        horizontal_spacing=0.02, vertical_spacing=0.1,
    )

    def to_np(t):
        return t.detach().numpy() if hasattr(t, "detach") else np.array(t)

    for h in range(n_heads):
        row = h // n_cols + 1
        col = h % n_cols + 1
        show_scale = (h == n_heads - 1)
        fig.add_trace(
            go.Heatmap(
                z=to_np(all_head_attn[h]),
                x=tokens, y=tokens,
                colorscale="Blues", zmin=0, zmax=1,
                showscale=show_scale,
                colorbar=dict(thickness=10, len=0.5) if show_scale else None,
            ),
            row=row, col=col,
        )

    fig.update_layout(
        title="All Attention Heads  (each row = one query, attends to key columns)",
        height=300 * n_rows,
        margin=dict(l=50, r=50, t=60, b=40),
    )
    return fig


def plot_head_comparison_bar(head_entropies: list, tokens: list) -> go.Figure:
    """
    Bar chart showing entropy of each head's attention distribution per query token.
    High entropy = diffuse attention. Low entropy = focused on one position.
    """
    import math
    n_heads = len(head_entropies)
    head_labels = [f"H{h + 1}" for h in range(n_heads)]

    fig = go.Figure()
    for tok_idx, token in enumerate(tokens):
        entropies = []
        for h in range(n_heads):
            weights = head_entropies[h][tok_idx]
            ent = -float(np.sum(weights * np.log(weights + 1e-9)))
            entropies.append(ent)
        fig.add_trace(go.Bar(
            name=token, x=head_labels, y=entropies,
        ))

    fig.update_layout(
        title="Attention Entropy per Head (higher = more diffuse attention)",
        xaxis_title="Head", yaxis_title="Entropy (nats)",
        barmode="group", height=380,
        margin=dict(l=50, r=30, t=50, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig

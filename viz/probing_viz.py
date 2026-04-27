"""
Probing visualisations — accuracy-by-layer charts and per-class breakdowns.
"""

import numpy as np
import plotly.graph_objects as go
import plotly.express as px


def plot_probe_accuracy(accuracies: list, layer_names: list, task_name: str = "POS Tagging"):
    """
    Bar + line chart showing probe accuracy at each layer depth.
    The peak layer is highlighted in red.

    Expected pattern:
      Layer 0 (embeddings) — surface, low accuracy
      Mid layers           — peak accuracy (syntax / semantics encoded)
      Top layers           — slight drop (specialised for the task, less general)
    """
    accs = list(accuracies)
    peak_idx = int(np.argmax(accs))
    bar_colors = ["#EF4444" if i == peak_idx else "#3B82F6" for i in range(len(accs))]

    fig = go.Figure()

    # Bars
    fig.add_trace(go.Bar(
        x=layer_names,
        y=accs,
        marker_color=bar_colors,
        name="Accuracy",
        text=[f"{a:.1%}" for a in accs],
        textposition="outside",
        opacity=0.85,
    ))

    # Trend line
    fig.add_trace(go.Scatter(
        x=layer_names,
        y=accs,
        mode="lines+markers",
        line=dict(color="#1F2937", width=2, dash="dot"),
        marker=dict(size=9),
        showlegend=False,
    ))

    # Peak annotation
    fig.add_annotation(
        x=layer_names[peak_idx],
        y=accs[peak_idx] + 0.06,
        text=f"Peak: {accs[peak_idx]:.1%}",
        showarrow=True,
        arrowhead=2,
        arrowcolor="#EF4444",
        font=dict(color="#EF4444", size=12),
    )

    fig.update_layout(
        title=f"Linear Probe Accuracy: {task_name}  (by layer depth)",
        xaxis_title="Layer",
        yaxis=dict(
            title="Test accuracy",
            range=[0, min(1.15, max(accs) + 0.15)],
            tickformat=".0%",
        ),
        height=420,
        margin=dict(l=55, r=30, t=60, b=60),
        showlegend=False,
    )
    return fig


def plot_per_class_accuracy(per_class_acc: list, class_names: list, layer_name: str):
    """
    Horizontal bar chart of accuracy for each POS class at a specific layer.
    Sorted by accuracy to make it easy to compare which tags are easy/hard.
    """
    pairs = sorted(zip(per_class_acc, class_names), reverse=True)
    sorted_acc, sorted_names = zip(*pairs) if pairs else ([], [])

    fig = go.Figure(go.Bar(
        x=list(sorted_acc),
        y=list(sorted_names),
        orientation="h",
        marker_color="#3B82F6",
        text=[f"{a:.1%}" for a in sorted_acc],
        textposition="outside",
    ))
    fig.update_layout(
        title=f"Per-Class Accuracy at  {layer_name}",
        xaxis=dict(range=[0, 1.15], tickformat=".0%", title="Accuracy"),
        yaxis_title="POS Tag",
        height=max(300, len(class_names) * 40 + 80),
        margin=dict(l=70, r=60, t=55, b=40),
    )
    return fig


def plot_probe_accuracy_heatmap(all_accuracies: np.ndarray, layer_names: list, class_names: list):
    """
    Heatmap: rows = POS classes, cols = layers.
    Shows which classes are learned early vs late.
    all_accuracies: [n_classes, n_layers]
    """
    text_annot = [[f"{v:.0%}" for v in row] for row in all_accuracies]
    fig = go.Figure(go.Heatmap(
        z=all_accuracies,
        x=layer_names,
        y=list(class_names),
        colorscale="Blues", zmin=0, zmax=1,
        text=text_annot, texttemplate="%{text}",
        colorbar=dict(title="accuracy", thickness=12, tickformat=".0%"),
    ))
    fig.update_layout(
        title="Per-Class Accuracy by Layer  (which POS tags are learned at which depth?)",
        height=max(320, len(class_names) * 38 + 100),
        yaxis_autorange="reversed",
        margin=dict(l=70, r=30, t=60, b=60),
    )
    return fig

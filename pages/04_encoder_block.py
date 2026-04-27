import streamlit as st
import numpy as np
import torch
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="4 · Encoder Block", layout="wide", page_icon="🧱")

from core.pretrained import load_t5, extract_layer_weights
from core.scratch_transformer import encoder_layer, rms_norm
from utils.tokenizer_utils import encode_text
from utils.sample_inputs import SAMPLE_TEXTS

# ── Header ────────────────────────────────────────────────────────────────────
st.title("4 · The Encoder Block")
st.markdown("""
> **The full building block — assembled.**
>
> One encoder block wraps multi-head attention and a feed-forward network
> inside **residual connections** and **layer normalisation**.
> These two additions are what make deep transformers trainable.
""")

st.latex(r"""
\begin{aligned}
x &\leftarrow x + \text{MultiHeadAttn}\bigl(\text{RMSNorm}(x)\bigr) \\
x &\leftarrow x + \text{FFN}\bigl(\text{RMSNorm}(x)\bigr)
\end{aligned}
""")
st.divider()

# ── Input ─────────────────────────────────────────────────────────────────────
sample_key = st.selectbox("Sample text", ["— custom —"] + list(SAMPLE_TEXTS.keys()),
                           key="enc_block_sample")
default_txt = SAMPLE_TEXTS.get(sample_key, "The quick brown fox jumps over the lazy dog")
text = st.text_input("Input text", value=default_txt, key="enc_block_text")

if not text.strip():
    st.info("Enter text above.")
    st.stop()

tokenizer, model = load_t5()
enc_tok = encode_text(text, tokenizer)
tokens = enc_tok["display_tokens"]
token_ids_t = torch.tensor(enc_tok["display_ids"])

layer_idx = st.selectbox("Encoder layer to inspect",
                          range(6), format_func=lambda i: f"Layer {i}",
                          key="enc_block_layer")

weights = extract_layer_weights(model, layer_idx)

with torch.no_grad():
    X_in = model.shared(token_ids_t).detach()
    result = encoder_layer(X_in, weights)

# Convenience tensors
X_input  = result["input"].detach().numpy()
X_normed = result["normed_for_attn"].detach().numpy()
X_attn   = result["attn_out"]["final_output"].detach().numpy()
X_res1   = result["after_attn"].detach().numpy()
X_normed2 = result["normed_for_ffn"].detach().numpy()
ffn_pre  = result["ffn_out"]["pre_act"].detach().numpy()
ffn_post = result["ffn_out"]["post_act"].detach().numpy()
X_ffn    = result["ffn_out"]["output"].detach().numpy()
X_out    = result["output"].detach().numpy()

show_dims = 48
dim_labels = [f"d{i}" for i in range(show_dims)]


def heatmap(z, y_labels, title, colorscale="RdBu_r", height=None):
    h = height or max(280, len(y_labels) * 34 + 80)
    fig = go.Figure(go.Heatmap(
        z=z[:, :show_dims], y=y_labels,
        x=dim_labels, colorscale=colorscale, zmid=0,
        colorbar=dict(thickness=10),
    ))
    fig.update_layout(
        title=title, height=h,
        yaxis_autorange="reversed",
        margin=dict(l=60, r=20, t=50, b=30),
    )
    return fig


# ═════════════════════════════════════════════════════════════════════════════
# BLOCK DIAGRAM  (top-level overview)
# ═════════════════════════════════════════════════════════════════════════════
st.subheader("① Architecture Overview")

boxes = [
    (0.45, "Input  x", "#E0F2FE", "#0EA5E9"),
    (0.37, "RMSNorm", "#F0FDF4", "#22C55E"),
    (0.28, "Multi-Head Attention", "#EFF6FF", "#3B82F6"),
    (0.19, "Add  (residual)", "#FFF7ED", "#F97316"),
    (0.11, "RMSNorm", "#F0FDF4", "#22C55E"),
    (0.04, "FFN  (×4 expand + ReLU + contract)", "#FAF5FF", "#8B5CF6"),
    (0.03 - 0.07, "Add  (residual)", "#FFF7ED", "#F97316"),
]

fig_diagram = go.Figure()
for y, label, fill, border in boxes:
    fig_diagram.add_shape(
        type="rect", x0=0.2, x1=0.8,
        y0=y, y1=y + 0.07,
        fillcolor=fill,
        line=dict(color=border, width=2),
    )
    fig_diagram.add_annotation(
        x=0.5, y=y + 0.035,
        text=f"<b>{label}</b>",
        showarrow=False, font=dict(size=13),
        xanchor="center", yanchor="middle",
    )

# Arrows between boxes (axref/ayref must be 'pixel', not 'paper')
arrow_ys = [0.44, 0.36, 0.27, 0.18, 0.10, 0.03]
for ay in arrow_ys:
    fig_diagram.add_annotation(
        x=0.5, y=ay,
        ax=0, ay=-18,           # pixel offset: tail 18px above arrowhead
        xref="paper", yref="paper", axref="pixel", ayref="pixel",
        showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=2,
        arrowcolor="#6B7280",
    )

# Residual bypass arrows
for skip_y0, skip_y1 in [(0.51, 0.19), (0.26, -0.04)]:
    fig_diagram.add_annotation(
        x=0.18, y=(skip_y0 + skip_y1) / 2,
        text="residual<br>bypass",
        showarrow=False, font=dict(size=10, color="#F97316"),
        xanchor="right",
    )

fig_diagram.update_layout(
    height=550,
    xaxis=dict(visible=False, range=[0, 1]),
    yaxis=dict(visible=False, range=[-0.1, 0.57]),
    margin=dict(l=80, r=20, t=10, b=10),
    plot_bgcolor="white",
)
col_diag, col_legend = st.columns([1, 1])
with col_diag:
    st.plotly_chart(fig_diagram, use_container_width=True)
with col_legend:
    st.markdown("""
**Component roles:**

🟦 **RMSNorm** (pre-norm)
Normalises the residual stream *before* each sublayer.
Stabilises training; prevents exploding/vanishing activations.

🔷 **Multi-Head Attention**
Allows every token to gather information from all other tokens.
Output has the same shape as the input: `[seq, d_model]`.

🟠 **Add (residual)**
The *original* `x` is added back after each sublayer:
`x ← x + sublayer(x)`.
This preserves the original information and enables gradient flow to skip layers.

🟣 **FFN (Feed-Forward Network)**
Point-wise MLP applied identically to every token.
Expands 512 → 2048 (×4) then contracts back.
Provides non-linear capacity that attention lacks.
""")

# ═════════════════════════════════════════════════════════════════════════════
# RESIDUAL CONNECTION DEEP DIVE
# ═════════════════════════════════════════════════════════════════════════════
st.divider()
st.subheader("② Residual Connection  —  why stacking works")

col_r1, col_r2 = st.columns(2)

with col_r1:
    st.markdown("""
The residual connection:
""")
    st.latex(r"x_{\text{out}} = x_{\text{in}} + \text{sublayer}(x_{\text{in}})")
    st.markdown("""
    
**Why it matters:**

1. **Gradient highway** — during backprop, gradients can flow through the `+` path
   directly, bypassing the sublayer entirely.  Deep networks without residuals suffer
   from vanishing gradients after ~10 layers.

2. **Information preservation** — the original token representation never gets
   *replaced*, only *augmented*.  New information is *added* to the stream, not substituted.

3. **Easy identity** — if a layer is unhelpful, the residual makes it easy for the
   model to learn the identity function (just push sublayer output → 0).
""")

# Delta visualisation: how much did attention change X?
with col_r2:
    delta = X_res1 - X_input   # X_in + attn_out - X_in = attn contribution
    delta_norms = [float(np.linalg.norm(delta[t])) for t in range(len(tokens))]
    input_norms = [float(np.linalg.norm(X_input[t])) for t in range(len(tokens))]
    ratios = [d / (n + 1e-9) for d, n in zip(delta_norms, input_norms)]

    fig_res = go.Figure()
    fig_res.add_trace(go.Bar(
        x=tokens, y=input_norms, name="||x_in||", marker_color="#93C5FD",
    ))
    fig_res.add_trace(go.Bar(
        x=tokens, y=delta_norms, name="||Δx|| (attention contribution)", marker_color="#F97316",
    ))
    fig_res.update_layout(
        title="Residual stream: input magnitude vs attention contribution",
        barmode="group", height=350,
        xaxis_title="Token", yaxis_title="L2 norm",
        margin=dict(l=50, r=20, t=55, b=60),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig_res, use_container_width=True)
    st.caption("Orange bars small? → this layer barely modified the representations (they 'pass through' via residual).")

# ═════════════════════════════════════════════════════════════════════════════
# LAYER NORM
# ═════════════════════════════════════════════════════════════════════════════
st.divider()
st.subheader("③ RMSNorm  —  stabilising activations")

st.markdown("T5 uses RMSNorm (no mean-centering, only RMS scaling + learned weight):")
st.latex(r"\text{RMSNorm}(x)_i = \gamma_i \cdot \frac{x_i}{\sqrt{\frac{1}{d}\sum_j x_j^2 + \varepsilon}}")

col_ln1, col_ln2 = st.columns(2)
with col_ln1:
    st.plotly_chart(heatmap(X_input, tokens, "x  (input to block)"), use_container_width=True)
with col_ln2:
    st.plotly_chart(heatmap(X_normed, tokens, "RMSNorm(x)  (before attention)"), use_container_width=True)
st.caption("Notice the normalised version has more uniform magnitude across tokens.")

# ═════════════════════════════════════════════════════════════════════════════
# FFN DEEP DIVE
# ═════════════════════════════════════════════════════════════════════════════
st.divider()
st.subheader("④ Feed-Forward Network  —  the 4× expansion")

st.markdown("""
The FFN is a simple two-layer MLP applied **position-wise** (each token independently):
""")
st.latex(r"\text{FFN}(x) = W_{\text{out}} \cdot \text{ReLU}\bigl(W_{\text{in}} \cdot x\bigr)")
st.latex(r"W_{\text{in}} \in \mathbb{R}^{2048 \times 512}, \quad W_{\text{out}} \in \mathbb{R}^{512 \times 2048}")

with st.expander("🔍 Why 4× expansion?"):
    st.markdown("""
The FFN provides **non-linear capacity** that the purely-linear attention step lacks.

The 4× expansion (512 → 2048) creates a higher-dimensional feature space where
the ReLU non-linearity can selectively activate different feature combinations —
more dimensions = more possible activation patterns.

Interestingly, LLM researchers have found that **individual FFN neurons often act
like key-value memories** — certain neurons activate for specific factual queries
(e.g., "Paris is the capital of" → specific FFN neurons fire before outputting "France").

The 4× ratio is empirically optimal: smaller → loss of capacity, larger → diminishing returns.
""")

col_f1, col_f2 = st.columns(2)
with col_f1:
    sparsity = float(np.mean(ffn_post < 1e-6))
    st.plotly_chart(
        heatmap(ffn_pre[:, :64], tokens, f"FFN: pre-ReLU  [seq × 2048]  (showing first 64 dims)", height=320),
        use_container_width=True,
    )
with col_f2:
    st.plotly_chart(
        heatmap(ffn_post[:, :64], tokens, f"FFN: post-ReLU  (sparsity = {sparsity:.1%})", height=320),
        use_container_width=True,
    )
st.caption(f"ReLU zeros out {sparsity:.1%} of intermediate activations — the FFN is **sparse** by design.")

# ═════════════════════════════════════════════════════════════════════════════
# FULL BLOCK: input vs. output
# ═════════════════════════════════════════════════════════════════════════════
st.divider()
st.subheader("⑤ Block Input vs Output")
st.markdown("How much did this full encoder block change the representations?")

col_io1, col_io2 = st.columns(2)
with col_io1:
    st.plotly_chart(heatmap(X_input, tokens, "Block input  x"), use_container_width=True)
with col_io2:
    st.plotly_chart(heatmap(X_out, tokens, "Block output  x′"), use_container_width=True)

total_delta = [float(np.linalg.norm(X_out[t] - X_input[t])) for t in range(len(tokens))]
fig_delta = go.Figure(go.Bar(
    x=tokens, y=total_delta,
    marker_color="#8B5CF6",
    text=[f"{v:.2f}" for v in total_delta], textposition="outside",
))
fig_delta.update_layout(
    title="Total representation change ||x′ − x|| per token",
    xaxis_title="Token", yaxis_title="L2 distance",
    height=320, margin=dict(l=50, r=20, t=55, b=50),
)
st.plotly_chart(fig_delta, use_container_width=True)
st.caption("Tokens changed more (taller bars) received more 'new information' from this block.")

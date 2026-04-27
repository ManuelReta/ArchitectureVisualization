import streamlit as st
import numpy as np
import torch

st.set_page_config(page_title="2 · Scaled Attention", layout="wide", page_icon="🎯")

from core.pretrained import load_t5, extract_layer_weights, get_all_hidden_states
from core.scratch_transformer import scaled_dot_product_attention, rms_norm
from utils.tokenizer_utils import encode_text
from utils.sample_inputs import SAMPLE_TEXTS
from viz.attention_viz import plot_step_visualization, STEP_META

# ── Header ────────────────────────────────────────────────────────────────────
st.title("2 · Scaled Dot-Product Attention")
st.markdown("""
> **The fundamental operation of every transformer.**
>
> Attention allows every token to *look at* every other token in a single parallel step —
> something no RNN can do.  This page walks through the five sub-operations
> with T5-small's *actual* trained weight matrices, so every matrix value is real.
""")

st.latex(r"""
\text{Attention}(Q,K,V) \;=\;
\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
""")

st.divider()

# ── Input & layer selector ────────────────────────────────────────────────────
col_inp, col_lay = st.columns([3, 1])
with col_inp:
    sample_key = st.selectbox("Sample text", ["— custom —"] + list(SAMPLE_TEXTS.keys()),
                               key="attn_sample")
    default_txt = SAMPLE_TEXTS.get(sample_key, "The cat sat on the mat")
    text = st.text_input("Input text", value=default_txt, key="attn_text")

with col_lay:
    layer_idx = st.selectbox(
        "Encoder layer (T5 weights)",
        options=list(range(6)),
        format_func=lambda i: f"Layer {i}",
        key="attn_layer",
    )
    head_idx = st.selectbox(
        "Head (for single-head view)",
        options=list(range(8)),
        format_func=lambda i: f"Head {i}",
        key="attn_head",
    )

if not text.strip():
    st.info("Enter text above.")
    st.stop()

tokenizer, model = load_t5()
enc = encode_text(text, tokenizer)
tokens = enc["display_tokens"]
token_ids_t = torch.tensor(enc["display_ids"])

# ── Build the input X — T5's actual embeddings + RMSNorm (pre-norm) ───────────
weights = extract_layer_weights(model, layer_idx)
with torch.no_grad():
    X_embed = model.shared(token_ids_t).detach()          # [seq, 512]
    X_normed = rms_norm(X_embed, weights["ln_attn"])       # pre-norm before attention

X = X_normed  # This is what T5 feeds into the attention projection

n_heads = weights["n_heads"]
d_kv = weights["d_kv"]
d_k = d_kv

W_q = weights["W_q"]  # [n_heads * d_kv, d_model]
W_k = weights["W_k"]
W_v = weights["W_v"]

# Project all heads, then pick the selected head slice
Q_all = X @ W_q.T   # [seq, n_heads * d_kv]
K_all = X @ W_k.T
V_all = X @ W_v.T

seq_len = X.shape[0]
Q_h = Q_all.view(seq_len, n_heads, d_kv).transpose(0, 1)[head_idx]  # [seq, d_kv]
K_h = K_all.view(seq_len, n_heads, d_kv).transpose(0, 1)[head_idx]
V_h = V_all.view(seq_len, n_heads, d_kv).transpose(0, 1)[head_idx]

step_data = scaled_dot_product_attention(Q_h, K_h, V_h)

# ── Step-through slider ───────────────────────────────────────────────────────
st.subheader("Step-through navigator")
st.caption("Move the slider one step at a time.  Read the explanation first, then inspect the matrix.")

step = st.slider(
    "Step  (0 = start, 4 = final output)",
    min_value=0, max_value=4, value=0,
    key="attn_step",
)

# ── Two-column layout: explanation (left) | visualisation (right) ─────────────
meta = STEP_META[step]

col_exp, col_viz = st.columns([1, 1.6])

with col_exp:
    st.markdown(f"### {meta['title']}")
    st.latex(meta["formula"])
    st.markdown(meta["explanation"])

    # Shape callout box
    shape_info = {
        0: f"Q, K, V: each `[{seq_len} × {d_kv}]`  (seq × d_kv)",
        1: f"scores: `[{seq_len} × {seq_len}]`  (seq × seq)",
        2: f"scaled: `[{seq_len} × {seq_len}]`,  scale = √{d_k} ≈ {d_k**0.5:.1f}",
        3: f"α: `[{seq_len} × {seq_len}]`,  rows sum to 1.0",
        4: f"output: `[{seq_len} × {d_kv}]`  (seq × d_kv)",
    }
    st.info(f"**Matrix shape:** {shape_info[step]}")

    # Parallel vs sequential callout on step 1
    if step == 1:
        st.success("""
**Why is this better than an RNN?**

An RNN computes token interactions *sequentially* — to connect token 1 to token 10
requires 9 intermediate steps, each potentially diluting the signal.

Here, **every pair is computed in one parallel matrix multiply** — the depth
of the computation graph is O(1) regardless of sequence length.
""")

with col_viz:
    fig = plot_step_visualization(step, step_data, tokens)
    st.plotly_chart(fig, use_container_width=True)

# ── Step breadcrumb ───────────────────────────────────────────────────────────
st.divider()
breadcrumb = ""
formula_chain = [
    "**X** → Q, K, V", "QKᵀ", "QKᵀ/√d_k", "softmax(…)", "softmax(…)·V"
]
for i, label in enumerate(formula_chain):
    if i < step:
        breadcrumb += f"~~{label}~~ → "
    elif i == step:
        breadcrumb += f"**▶ {label}** → "
    else:
        breadcrumb += f"{label} → "
st.markdown("**Progress:** " + breadcrumb.rstrip(" → "))

# ── Attention weight inspector ────────────────────────────────────────────────
if step >= 3:
    st.subheader("Attention weight inspector")
    st.markdown("Select a query token to see its attention distribution over the sequence.")

    attn_np = step_data["attn_weights"].detach().numpy()
    query_tok_idx = st.selectbox("Query token", range(len(tokens)),
                                  format_func=lambda i: f"[{i}] {tokens[i]}",
                                  key="attn_query_inspector")
    distribution = attn_np[query_tok_idx]

    import plotly.graph_objects as go
    bar_colors = [
        "#3B82F6" if i != query_tok_idx else "#EF4444"
        for i in range(len(tokens))
    ]
    fig_bar = go.Figure(go.Bar(
        x=tokens,
        y=distribution.tolist(),
        marker_color=bar_colors,
        text=[f"{v:.3f}" for v in distribution],
        textposition="outside",
    ))
    fig_bar.update_layout(
        title=f"Attention from  '{tokens[query_tok_idx]}'  to each key token",
        xaxis_title="Key Token",
        yaxis=dict(title="Attention weight", range=[0, max(distribution) * 1.25]),
        height=360,
        margin=dict(l=50, r=30, t=55, b=50),
    )
    st.plotly_chart(fig_bar, use_container_width=True)
    st.caption(f"Token '{tokens[query_tok_idx]}' attends most to "
               f"'{tokens[int(np.argmax(distribution))]}' "
               f"(weight: {distribution.max():.3f})")

# ── Full formula reference ────────────────────────────────────────────────────
with st.expander("📐 Complete formula reference"):
    st.latex(r"""
\underbrace{Q = XW_Q^\top,\; K = XW_K^\top,\; V = XW_V^\top}_{\text{step 1: projections}}
""")
    st.latex(r"""
\underbrace{\text{scores} = QK^\top}_{\text{step 2}}
\quad\xrightarrow{\div\sqrt{d_k}}\quad
\underbrace{\text{scaled\_scores}}_{\text{step 3}}
\quad\xrightarrow{\text{softmax}}\quad
\underbrace{\alpha}_{\text{step 4}}
\quad\xrightarrow{\times V}\quad
\underbrace{\text{output}}_{\text{step 5}}
""")
    st.markdown(f"""
**Current configuration (T5-small, Layer {layer_idx}, Head {head_idx}):**
| Parameter | Value |
|-----------|-------|
| `d_model` | 512 |
| `n_heads` | 8 |
| `d_kv` (per head) | {d_kv} |
| `sqrt(d_kv)` | {d_kv**0.5:.2f} |
| Sequence length | {seq_len} |
| Attention matrix size | {seq_len} × {seq_len} = {seq_len*seq_len} values |
""")

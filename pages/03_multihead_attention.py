import streamlit as st
import numpy as np
import torch

st.set_page_config(page_title="3 · Multi-Head Attention", layout="wide", page_icon="🔀")

from core.pretrained import load_t5, extract_layer_weights
from core.scratch_transformer import multi_head_attention, rms_norm
from utils.tokenizer_utils import encode_text
from utils.sample_inputs import SAMPLE_TEXTS
from viz.attention_viz import plot_all_heads, plot_head_comparison_bar, plot_attention_heatmap

# ── Header ────────────────────────────────────────────────────────────────────
st.title("3 · Multi-Head Attention")
st.markdown("""
> **Why one attention head isn't enough.**
>
> A single attention head can only ask one question about each token at a time.
> Multi-head attention runs **h independent heads in parallel**, each with its own
> learned projection matrices — allowing the model to simultaneously attend to
> syntactic structure, coreference, semantic similarity, and more.
""")
st.latex(r"""
\text{MultiHead}(Q,K,V) = \text{Concat}(h_1, \ldots, h_H)\, W^O
\qquad h_i = \text{Attention}(Q W_i^Q,\; K W_i^K,\; V W_i^V)
""")
st.divider()

# ── Controls ──────────────────────────────────────────────────────────────────
col_inp, col_ctrl = st.columns([3, 1])
with col_inp:
    sample_key = st.selectbox("Sample text", ["— custom —"] + list(SAMPLE_TEXTS.keys()),
                               key="mha_sample")
    default_txt = SAMPLE_TEXTS.get(sample_key, "She carefully opened the heavy ancient door")
    text = st.text_input("Input text", value=default_txt, key="mha_text")

with col_ctrl:
    layer_idx = st.selectbox(
        "Encoder layer",
        options=list(range(6)),
        format_func=lambda i: f"Layer {i}",
        key="mha_layer",
    )

if not text.strip():
    st.info("Enter text above.")
    st.stop()

tokenizer, model = load_t5()
enc = encode_text(text, tokenizer)
tokens = enc["display_tokens"]
token_ids_t = torch.tensor(enc["display_ids"])

weights = extract_layer_weights(model, layer_idx)
n_heads = weights["n_heads"]
d_kv = weights["d_kv"]

with torch.no_grad():
    X_embed = model.shared(token_ids_t).detach()
    X = rms_norm(X_embed, weights["ln_attn"])

# Run full multi-head attention
with torch.no_grad():
    mha_out = multi_head_attention(
        X,
        weights["W_q"], weights["W_k"], weights["W_v"], weights["W_o"],
        n_heads=n_heads, d_kv=d_kv,
    )

# Collect per-head attention weights
head_attn_weights = [
    r["attn_weights"].detach().numpy()
    for r in mha_out["head_results"]
]

# ── Section 1: All heads grid ─────────────────────────────────────────────────
st.subheader("① All Heads in Parallel")
st.markdown(f"""
T5-small runs **{n_heads} heads simultaneously**.
Each head has its own `W_Q`, `W_K`, `W_V` matrices of size `[{d_kv}, 512]`,
giving `d_k = d_v = {d_kv}` per head  (512 / {n_heads} = {d_kv}).

Examine the heatmaps below:  heads that look different from each other
are learning *different types of relationships*.
""")

fig_all = plot_all_heads(head_attn_weights, tokens)
st.plotly_chart(fig_all, use_container_width=True)

with st.expander("🔍 Why do different heads attend to different positions?"):
    st.markdown("""
Each head starts with different random initialisations and is exposed to the same
gradient signal during training.  Because they all feed into the same final projection
`W_O`, there is **no benefit** to two heads learning the same pattern —
the model naturally pushes them to specialise.

Common specialisations observed in pre-trained transformers:
- **Local heads** — attend mainly to adjacent tokens (syntactic dependencies)
- **Global / sentence-level heads** — attend to the `[CLS]` or first token
- **Coreference heads** — attend from a pronoun back to its antecedent
- **Positional heads** — attend to a fixed relative offset (e.g., always -1)

No head is manually assigned a role; specialisation is purely emergent.
""")

# ── Section 2: Head comparison ────────────────────────────────────────────────
st.subheader("② Head Entropy Comparison")
st.markdown("""
**Entropy** measures how *concentrated* vs *diffuse* each head's attention is.
- **Low entropy** → the head focuses sharply on one or two positions (specialist).
- **High entropy** → the head distributes attention broadly (generalist).
""")
fig_ent = plot_head_comparison_bar(head_attn_weights, tokens)
st.plotly_chart(fig_ent, use_container_width=True)

# ── Section 3: Individual head inspector ─────────────────────────────────────
st.subheader("③ Individual Head Drilldown")
col_headsel, col_desc = st.columns([1, 2])
with col_headsel:
    chosen_head = st.selectbox("Inspect head", range(n_heads),
                                format_func=lambda i: f"Head {i}", key="chosen_head")
with col_desc:
    chosen_attn = head_attn_weights[chosen_head]
    top_pairs = []
    for q in range(len(tokens)):
        k = int(np.argmax(chosen_attn[q]))
        top_pairs.append((float(chosen_attn[q, k]), tokens[q], tokens[k]))
    top_pairs.sort(reverse=True)
    st.markdown("**Strongest attention links in this head:**")
    for weight, src, tgt in top_pairs[:4]:
        st.markdown(f"- `{src}` → `{tgt}`  (w = {weight:.3f})")

fig_single = plot_attention_heatmap(
    head_attn_weights[chosen_head], tokens,
    title=f"Head {chosen_head} — Attention Weights",
)
st.plotly_chart(fig_single, use_container_width=True)

# ── Section 4: Concatenation + W_O projection ─────────────────────────────────
st.subheader("④ Concatenation → Output Projection")
st.markdown("""
After all heads compute their outputs, they are **concatenated** and projected
back to `d_model` through a shared learned matrix `W_O`:
""")
st.latex(r"""
\text{Output} = \underbrace{\bigl[h_1 \;\|\; h_2 \;\|\; \cdots \;\|\; h_H\bigr]}_{\text{concat } [seq \times (H \cdot d_{kv})]} \cdot W^O
\qquad W^O \in \mathbb{R}^{(H \cdot d_{kv}) \times d_{\text{model}}}
""")

import plotly.graph_objects as go
from plotly.subplots import make_subplots

concat = mha_out["concat_output"].detach().numpy()  # [seq, n_heads*d_kv]
final_out = mha_out["final_output"].detach().numpy()  # [seq, d_model]

fig_proj = make_subplots(
    rows=1, cols=2,
    subplot_titles=[
        f"Concatenated heads  [{len(tokens)} × {n_heads * d_kv}]",
        f"After W_O projection  [{len(tokens)} × 512]",
    ],
    horizontal_spacing=0.06,
)
for col_i, (mat, _title) in enumerate([(concat, "concat"), (final_out, "projected")], 1):
    fig_proj.add_trace(go.Heatmap(
        z=mat[:, :64],
        y=tokens,
        colorscale="RdBu_r", zmid=0,
        showscale=(col_i == 2),
        colorbar=dict(thickness=10) if col_i == 2 else None,
    ), row=1, col=col_i)

fig_proj.update_layout(
    height=max(300, 40 * len(tokens) + 100),
    yaxis_autorange="reversed",
    yaxis2_autorange="reversed",
    margin=dict(l=60, r=30, t=55, b=40),
    title=f"Projection: first 64 of {n_heads * d_kv} / 512 dims shown",
)
st.plotly_chart(fig_proj, use_container_width=True)

with st.expander("🔍 Why does W_O matter?"):
    st.markdown("""
After concatenation, each head's output occupies a separate `d_kv`-dimensional *slice*
of the concatenated vector.  Without `W_O`, the heads would remain isolated.

`W_O` allows the model to **mix information across heads** — head 2 can influence
what head 5's output contributes to the final representation.
`W_O` is learned jointly with all other weights, so the model decides how to combine.
""")

# ── Section 5: d_model slider (educational) ───────────────────────────────────
with st.expander("📐 Vary d_model / n_heads  (educational)"):
    st.markdown("""
In this app the actual computation uses T5's fixed `d_model=512, n_heads=8`.
The widget below shows how changing these hyperparameters affects the derived dimensions.
""")
    c1, c2 = st.columns(2)
    with c1:
        demo_d_model = st.slider("d_model", 64, 1024, 512, step=64, key="demo_dmodel")
    with c2:
        max_heads = demo_d_model // 16
        demo_heads = st.slider("n_heads", 1, max_heads, min(8, max_heads), key="demo_heads")

    demo_dkv = demo_d_model // demo_heads
    st.markdown(f"""
| Parameter | Value |
|-----------|-------|
| `d_model` | {demo_d_model} |
| `n_heads` | {demo_heads} |
| `d_kv = d_model / n_heads` | **{demo_dkv}** |
| Attention matrix per head | {demo_dkv} × {demo_dkv} |
| W_O shape | {demo_heads * demo_dkv} × {demo_d_model} |
| Total attention params (one layer) | {4 * demo_d_model * demo_d_model:,} |
""")
    st.info(
        "More heads means smaller per-head dimension — each head captures a *finer-grained* "
        "but *lower-capacity* relationship.  T5-small's 8 heads × 64 dims is a classic tradeoff."
    )

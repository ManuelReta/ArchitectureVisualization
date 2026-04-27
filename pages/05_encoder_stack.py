import streamlit as st
import numpy as np
import torch

st.set_page_config(page_title="5 · Encoder Stack", layout="wide", page_icon="🏗️")

from core.pretrained import load_t5, extract_all_layer_weights, get_all_hidden_states
from core.scratch_transformer import encoder_stack
from utils.tokenizer_utils import encode_text
from utils.sample_inputs import SAMPLE_TEXTS
from viz.layer_viz import (
    plot_pca_per_layer,
    plot_l2_norm_evolution,
    plot_cka_matrix,
    plot_representation_delta,
    plot_residual_stream_token,
)

# ── Header ────────────────────────────────────────────────────────────────────
st.title("5 · Encoder Stack  —  Why Does Stacking Work?")
st.markdown("""
> **Each encoder layer adds a new "perspective" on the input.**
>
> Shallow layers encode surface features (word identity, position, punctuation).
> Deeper layers encode increasingly abstract, contextual, and semantic features.
> This page lets you watch that transformation happen — step by step.
""")
st.divider()

# ── Input ─────────────────────────────────────────────────────────────────────
sample_key = st.selectbox("Sample text", ["— custom —"] + list(SAMPLE_TEXTS.keys()),
                           key="stack_sample")
default_txt = SAMPLE_TEXTS.get(sample_key, "The bank by the river bank")
text = st.text_input("Input text", value=default_txt, key="stack_text")

if not text.strip():
    st.info("Enter text above.")
    st.stop()

tokenizer, model = load_t5()
enc_tok = encode_text(text, tokenizer)
tokens = enc_tok["display_tokens"]

# Get hidden states from T5 (all 7 = embed + 6 layers)
hs_data = get_all_hidden_states(model, tokenizer, text)
all_hs = hs_data["hidden_states"]       # [7, seq, 512]  (numpy)
t5_tokens = hs_data["tokens"]
n_layers_full = all_hs.shape[0] - 1    # 6

# Layer count slider
n_layers_show = st.slider(
    "Number of encoder layers to visualise",
    min_value=1, max_value=n_layers_full, value=n_layers_full,
    key="stack_n_layers",
)

hs_subset = [all_hs[i] for i in range(n_layers_show + 1)]  # embed + chosen layers

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 1: PCA per layer
# ═════════════════════════════════════════════════════════════════════════════
st.subheader("① Representations at Each Layer (2D PCA)")
st.markdown("""
PCA collapses 512 dimensions to 2 for visual comparison across layers.
Watch how tokens that start clustered (similar spelling) **spread apart**
as the encoder adds contextual meaning.
""")

fig_pca = plot_pca_per_layer(hs_subset, tokens, max_layers=n_layers_show + 1)
st.plotly_chart(fig_pca, use_container_width=True)

with st.expander("🔍  Early layers vs Deep layers — what's stored?"):
    st.markdown("""
Studies of BERT and T5 consistently show a depth gradient:

| Depth | What's encoded |
|-------|---------------|
| Layer 0  | Token identity, subword morphology |
| Layers 1–2 | Part-of-speech, basic surface syntax |
| Layers 3–4 | Syntactic dependencies, coreference |
| Layers 5–6 | Semantic roles, world-knowledge facts |

This is why **probing** (page 7) uses a linear classifier per layer —
if a linear probe can predict POS at layer 2 better than layer 0,
it means the representation has become more *linearly separable* by that property.
""")

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 2: L2 norm evolution
# ═════════════════════════════════════════════════════════════════════════════
st.divider()
st.subheader("② Representation Magnitude  (L2 norm per layer)")
st.markdown("""
The **L2 norm** of each token's hidden state tells us how much information
has been accumulated (larger = more activation energy).
""")
fig_l2 = plot_l2_norm_evolution(hs_subset, tokens)
st.plotly_chart(fig_l2, use_container_width=True)

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 3: Representation delta
# ═════════════════════════════════════════════════════════════════════════════
st.divider()
st.subheader("③ How Much Does Each Layer Change the Representations?")
st.markdown("""
Mean L2 distance between token representations at consecutive layers.
High bars = a layer that makes large changes.  Low bars = a layer that mostly
passes information through (the residual connection dominates).
""")
fig_delta = plot_representation_delta(hs_subset, tokens)
st.plotly_chart(fig_delta, use_container_width=True)

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 4: CKA similarity matrix
# ═════════════════════════════════════════════════════════════════════════════
st.divider()
st.subheader("④ CKA Similarity Between Layers")
st.markdown("""
**Centered Kernel Alignment (CKA)** measures whether two layers share the same
*geometric structure* — regardless of rotation or scaling.

- **1.0** = same representational geometry (layers are redundant)
- **Low off-diagonal** = layers are learning genuinely different features
""")
fig_cka = plot_cka_matrix(hs_subset)
st.plotly_chart(fig_cka, use_container_width=True)

with st.expander("🔍  Complexity ceiling and over-smoothing"):
    st.markdown("""
**Does stacking always help?**

No.  There are two well-documented failure modes:

1. **Over-smoothing** — in very deep transformers (>24 layers with small data),
   representations of different tokens converge to the same vector.
   The CKA matrix will show values near 1 for all deep layers (nothing new being learned).

2. **Diminishing returns** — after a certain depth, new layers mostly copy
   the previous layer's output.  The CKA off-diagonal values tell this story:
   if CKA(L5, L6) ≈ 0.99, layer 6 added almost nothing new.

T5-small with 6 layers is in the sweet spot — you can see each layer contribute
meaningfully (CKA < 0.95 between well-separated layers) without redundancy.
""")

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 5: Residual stream for a single token
# ═════════════════════════════════════════════════════════════════════════════
st.divider()
st.subheader("⑤ Residual Stream  —  one token's journey")
st.markdown("""
The residual stream is the running vector for a single token as it passes through
all layers.  Each layer **adds its contribution** — the stream is a cumulative sum.
""")
token_choice = st.select_slider(
    "Select token",
    options=list(range(len(tokens))),
    format_func=lambda i: tokens[i],
    key="stream_tok",
)
fig_stream = plot_residual_stream_token(hs_subset, tokens, token_choice)
st.plotly_chart(fig_stream, use_container_width=True)
st.caption(
    "Each coloured line is one layer's version of the selected token vector "
    "(first 32 dims).  Diverging lines = layers that made big changes to those dimensions."
)

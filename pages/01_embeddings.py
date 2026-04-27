import streamlit as st
import numpy as np
import torch

st.set_page_config(page_title="1 · Embeddings", layout="wide", page_icon="🔤")

from core.pretrained import load_t5
from core.scratch_transformer import sinusoidal_positional_encoding
from utils.tokenizer_utils import encode_text, encode_timeseries
from utils.sample_inputs import SAMPLE_TEXTS, SAMPLE_TIMESERIES
from viz.embedding_viz import (
    plot_embedding_matrix,
    plot_positional_encoding,
    plot_combined_embedding,
    plot_cosine_similarity_matrix,
    plot_pca_embeddings,
    plot_timeseries_bucketing,
)

# ── Header ────────────────────────────────────────────────────────────────────
st.title("1 · Embeddings: From Tokens to Vectors")
st.markdown("""
> **Core question: how does the transformer *see* your input?**
>
> Before any computation happens, the input must be converted from discrete symbols
> (words, characters, numbers) into continuous vectors of fixed size — the **embedding space**.
> This page traces every step of that conversion and shows exactly what information is
> encoded, and what is inevitably lost.
""")

st.divider()

# ── Mode selector ─────────────────────────────────────────────────────────────
col_mode, col_input = st.columns([1, 3])
with col_mode:
    mode = st.radio("Input type", ["📝 Text", "📈 Time Series"], key="mode_embed")
    st.caption("Both use the same embedding pipeline — only the tokenisation differs.")

tokenizer, model = load_t5()

# ═════════════════════════════════════════════════════════════════════════════
# TEXT PATH
# ═════════════════════════════════════════════════════════════════════════════
if mode == "📝 Text":
    with col_input:
        sample_name = st.selectbox("Load a sample", ["— custom —"] + list(SAMPLE_TEXTS.keys()),
                                   key="embed_sample_text")
        default_text = SAMPLE_TEXTS.get(sample_name, "The bank by the river bank")
        text = st.text_input("Your text", value=default_text, key="embed_text")

    if not text.strip():
        st.info("Enter some text above to start.")
        st.stop()

    enc = encode_text(text, tokenizer)
    tokens = enc["display_tokens"]
    token_ids = enc["display_ids"]

    # ── Section 1: Tokenisation ───────────────────────────────────────────
    st.subheader("① Tokenisation  —  words → token IDs")
    st.markdown("""
T5 uses **SentencePiece** subword tokenisation. The vocabulary has **32 128** entries.
Words starting with `▁` (visible border) are word-start tokens;
subsequent pieces belong to the same word.
""")

    # Token pills
    pill_html = " ".join(
        f'<span style="background:#EFF6FF;border:1px solid #93C5FD;border-radius:6px;'
        f'padding:3px 8px;font-family:monospace;font-size:0.9em">'
        f'<b>{t}</b> <span style="color:#6B7280">#{tid}</span></span>'
        for t, tid in zip(tokens, token_ids)
    )
    st.markdown(pill_html, unsafe_allow_html=True)
    st.caption(f"{len(tokens)} tokens")

    with st.expander("🔍 Why subword tokenisation?"):
        st.markdown("""
**The tradeoff:** Word-level vocabularies miss rare/new words entirely.
Character-level vocabularies lose the natural unit of meaning.
SentencePiece finds the optimal split that keeps a vocabulary of ~32 k pieces
while covering virtually any text.

**What gets lost:** Morphological information can be fragmented.
  `"unbelievable"` → `["▁un", "believ", "able"]` — the model must *reconstruct* the whole
  word meaning from its pieces, which it learns to do through attention.
""")

    # ── Section 2: Embedding Matrix ───────────────────────────────────────
    st.subheader("② Embedding Lookup Table")
    st.markdown("""
Each token ID is an **index** into a learned weight matrix of shape
`[32 128, 512]`.  The row at that index is the token's initial vector representation.
""")
    st.latex(r"e_i = W_{\text{embed}}[\text{token\_id}_i] \quad \in \mathbb{R}^{512}")

    embed_matrix = model.shared.weight.detach().numpy()
    token_embeds = embed_matrix[token_ids]  # [seq, 512]

    highlight = st.select_slider(
        "Highlight a token",
        options=list(range(len(tokens))),
        format_func=lambda i: tokens[i],
        key="embed_highlight",
    )

    fig_em = plot_embedding_matrix(token_embeds, tokens, highlight_idx=highlight)
    st.plotly_chart(fig_em, use_container_width=True)

    with st.expander("🔍 The polysemy problem — and how attention solves it"):
        if "bank" in text.lower():
            st.markdown("""
**'bank'** appears (possibly) multiple times in your text.
At this stage, *every occurrence of 'bank' produces the **same** embedding vector*,
regardless of whether it means a financial institution or a river bank.

This is the fundamental limitation of static (context-free) embeddings like Word2Vec.

**The transformer's answer:** through attention, by layer 3–4 the hidden state of each
'bank' token will have incorporated context from surrounding tokens and will be
measurably different.  We'll see this in the **Encoder Stack** page.
""")
        else:
            st.markdown("""
Try the sample input **"The bank by the river bank"** to see polysemy in action.

At this stage every token gets a **unique, context-free** embedding vector.
The transformer learns to disambiguate through attention in later layers.
""")

    # ── Section 3: Cosine Similarity ──────────────────────────────────────
    st.subheader("③ Token Similarity in Embedding Space")
    st.markdown("""
Cosine similarity measures the *angle* between two vectors: **1.0** = same direction,
**0** = orthogonal, **−1** = opposite.  Tokens with similar meanings trained together
often cluster in the same region of embedding space.
""")
    fig_sim = plot_cosine_similarity_matrix(token_embeds, tokens)
    st.plotly_chart(fig_sim, use_container_width=True)

    # ── Section 4: PCA ────────────────────────────────────────────────────
    st.subheader("④ Token Embeddings in 2D  (PCA)")
    st.markdown("""
PCA collapses 512 dimensions → 2 for visual inspection.
Nearby tokens share geometric neighbourhood in embedding space.
""")
    fig_pca = plot_pca_embeddings(token_embeds, tokens)
    st.plotly_chart(fig_pca, use_container_width=True)

    # ── Section 5: Positional Encoding ───────────────────────────────────
    st.subheader("⑤ Positional Encoding  —  adding sequence order")
    st.markdown("""
The embedding lookup is **permutation-invariant** — it carries only identity information,
not position.  The standard transformer (Vaswani et al., 2017) adds a **sinusoidal
positional encoding** directly to the token embedding:
""")
    st.latex(r"""
E_{\text{total}} = E_{\text{token}}[i] + PE[\text{pos}]
""")
    st.latex(r"""
PE_{(pos,\, 2i)}   = \sin\!\left(\tfrac{pos}{10000^{2i/d}}\right), \quad
PE_{(pos,\, 2i+1)} = \cos\!\left(\tfrac{pos}{10000^{2i/d}}\right)
""")

    col_pe_a, col_pe_b = st.columns([2, 1])
    with col_pe_a:
        fig_pe = plot_positional_encoding(seq_len=max(len(tokens), 20), d_model=64)
        st.plotly_chart(fig_pe, use_container_width=True)
    with col_pe_b:
        st.markdown("""
**Why sinusoidal?**
- Values stay bounded in [−1, 1] for any sequence length
- For any fixed offset *k*, **PE(pos+k)** is a linear function of **PE(pos)**
  → the model can learn relative distances
- Generalises to sequences longer than those seen during training

**T5's approach:**
T5 uses **relative position bias** — a learned table of scalars added directly
to the attention logits — instead of adding a PE vector to the embeddings.
""")

    with st.expander("⑥ Combined embedding: token + positional (decomposition)"):
        st.markdown("Select any token to see how the two signals combine to form the final input vector.")
        sel = st.selectbox("Token to decompose", range(len(tokens)),
                           format_func=lambda i: tokens[i], key="decompose_tok")
        pe_full = sinusoidal_positional_encoding(len(tokens), 512)
        tv = token_embeds[sel]
        pv = pe_full[sel].numpy()
        cv = tv + pv
        fig_comb = plot_combined_embedding(tv, pv, cv, tokens[sel])
        st.plotly_chart(fig_comb, use_container_width=True)

# ═════════════════════════════════════════════════════════════════════════════
# TIME SERIES PATH
# ═════════════════════════════════════════════════════════════════════════════
else:
    with col_input:
        sample_name_ts = st.selectbox("Load a sample", ["— custom —"] + list(SAMPLE_TIMESERIES.keys()),
                                      key="embed_sample_ts")
        default_ts_vals = SAMPLE_TIMESERIES.get(sample_name_ts, SAMPLE_TIMESERIES["Sine wave"])
        default_ts_str = ",".join(str(v) for v in default_ts_vals)
        ts_raw = st.text_input("Values (comma-separated)", value=default_ts_str, key="embed_ts")

    try:
        values = [float(v.strip()) for v in ts_raw.split(",") if v.strip()]
    except ValueError:
        st.error("Please enter valid comma-separated numbers (e.g. 1.0, 2.5, 1.8).")
        st.stop()

    if len(values) < 2:
        st.info("Enter at least 2 values.")
        st.stop()

    n_bins = st.slider("Vocabulary size (number of bins)", 10, 100, 50, key="bins_slider")

    result = encode_timeseries(values, n_bins=n_bins)

    # ── Section 1: Bucketisation ─────────────────────────────────────────
    st.subheader("① Bucketisation  —  continuous values → discrete tokens")
    st.markdown(f"""
The continuous range `[{min(values):.3f}, {max(values):.3f}]` is divided into
**{n_bins} equal-width bins** of width `{result['bin_width']:.4f}`.
Each value is mapped to the index of its bin — this is the **token ID**.

The token ID plays the exact same role as a word's vocabulary index in the text path.
""")

    c1, c2, c3 = st.columns(3)
    c1.metric("Values", len(values))
    c2.metric("Vocabulary size", n_bins)
    c3.metric("Reconstruction MAE", f"{result['precision_loss']:.4f}")

    fig_ts = plot_timeseries_bucketing(values, result["bins"], result["bucket_ids"],
                                       result["bucket_centers"])
    st.plotly_chart(fig_ts, use_container_width=True)

    with st.expander("🔍 What gets lost: precision vs vocabulary tradeoff"):
        bin_width = result["bin_width"]
        st.markdown(f"""
With **{n_bins} bins** the maximum single-value rounding error is `bin_width / 2 = {bin_width/2:.4f}`.

| Bins | Max error | Vocabulary size |
|------|-----------|-----------------|
| 10   | {(max(values)-min(values))/20:.4f} | 10 |
| 50   | {(max(values)-min(values))/100:.4f} | 50 |
| 100  | {(max(values)-min(values))/200:.4f} | 100 |

**More bins = less precision loss, but:**
- The embedding table grows larger
- Many bins may never be used (sparse vocabulary)
- The model needs more data to learn meaningful embeddings for each bin

This is the same vocabulary-size tradeoff as in NLP — you want just enough tokens
to be expressive without having so many that training data per token is sparse.
""")

    # ── Section 2: Token Embedding for Buckets ────────────────────────────
    st.subheader("② From Bucket IDs to Embedding Vectors")
    st.markdown("""
After bucketisation, each timestep has a **bucket ID** that indexes into an embedding table —
*exactly the same mechanism as a text token*.

Below we show the embedding lookup for the active bucket IDs in your sequence
using a small randomly-initialised embedding table for illustration.
(In a trained model these would be learned to capture the semantics of each bucket.)
""")
    token_labels = result["token_labels"]
    bid_arr = result["bucket_ids"]
    rng = np.random.default_rng(seed=42)
    demo_embed = rng.standard_normal((n_bins, 32)) * 0.1
    ts_embeds = demo_embed[bid_arr]

    highlight_ts = st.select_slider(
        "Highlight a timestep",
        options=list(range(len(token_labels))),
        format_func=lambda i: token_labels[i],
        key="ts_embed_highlight",
    )
    fig_ts_em = plot_embedding_matrix(ts_embeds, token_labels, highlight_idx=highlight_ts)
    st.plotly_chart(fig_ts_em, use_container_width=True)

    # ── Section 3: Positional Encoding ───────────────────────────────────
    st.subheader("③ Positional Encoding  —  adding temporal order")
    st.markdown("""
The bucket (token) embedding contains only *what value is here* — not *when it occurred*.
Positional encoding re-introduces the temporal order, just as it does for text.

The architecture is completely symmetric: whether your token is a subword or a bucket,
the transformer processes it identically from this point forward.
""")
    fig_pe_ts = plot_positional_encoding(seq_len=max(len(values), 20), d_model=64)
    st.plotly_chart(fig_pe_ts, use_container_width=True)

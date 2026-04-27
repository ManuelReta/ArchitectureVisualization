import os
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import streamlit as st

st.set_page_config(
    page_title="Transformer Visualizer",
    layout="wide",
    page_icon="🤖",
    initial_sidebar_state="expanded",
)

st.title("🤖 Interactive Transformer Architecture Visualizer")
st.markdown("*Built from scratch — powered by T5-small's real weights*")
st.divider()

# ── Overview ──────────────────────────────────────────────────────────────────
col_left, col_right = st.columns([3, 2])

with col_left:
    st.markdown("""
### What is this?

An interactive, step-by-step exploration of the transformer encoder architecture.
Every operation is implemented as **raw PyTorch tensor math** — no black-box modules.
All weight matrices are extracted from **Google's T5-small** (downloaded once, ~242 MB),
so you're seeing what an actual pretrained model computes, not toy random numbers.

### How to use it

Use the **sidebar** to navigate between the seven pages:

| Page | Topic |
|------|-------|
| **1 · Embeddings**         | From tokens/numbers to vectors; polysemy; sinusoidal PE |
| **2 · Scaled Attention**   | The 5-step attention formula, step-by-step with real weights |
| **3 · Multi-Head Attention**| All 8 heads in parallel; head entropy; W_O projection |
| **4 · Encoder Block**      | Residual + RMSNorm + FFN assembled; the 4× trick |
| **5 · Encoder Stack**      | Why stacking works; PCA by layer; CKA; residual stream |
| **6 · LSTM Baseline**      | The architecture transformers replaced; why they lost |
| **7 · Probing**            | Linear classifiers per layer; the "what does each layer know?" curve |

Each page accepts **your own text** input.  Most pages also accept time-series input.
""")

with col_right:
    st.markdown("""
### The Big Picture

```
Your input text (or time series)
         │
         ▼
   ┌─────────────┐
   │  Tokeniser  │  words → token IDs
   └──────┬──────┘
          ▼
   ┌─────────────┐
   │  Embeddings │  ID → 512-dim vector
   └──────┬──────┘
          ▼
   ┌─────────────┐
   │  Encoder L0 │  ← attn + FFN + residual
   ├─────────────┤
   │  Encoder L1 │      (page 4 = one block)
   ├─────────────┤
   │      ⋮      │      (page 5 = the stack)
   ├─────────────┤
   │  Encoder L5 │
   └──────┬──────┘
          ▼
   Contextualised token representations
   (every token "knows" the full sentence)
```
""")
    st.info("""
**Phase 8 — Decoder**

The decoder is deliberately deferred until the encoder
is fully understood.  When ready, it adds:
- Masked self-attention (causal)
- Cross-attention (Q from decoder, K/V from encoder)

T5's decoder weights are already downloaded.
""")

st.divider()

# ── Key concepts reference ────────────────────────────────────────────────────
st.subheader("Quick Concept Reference")

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("""
**Embedding**  
A lookup table mapping discrete token IDs to continuous vectors.
Training learns the vectors.

$$E_\\text{total} = E_\\text{token}[i] + PE[\\text{pos}]$$

**Polysemy problem:** 'bank' has one vector regardless
of context — attention fixes this in later layers.
""")

with c2:
    st.markdown(r"""
**Scaled Attention**

$$\text{Attn}(Q,K,V) = \text{softmax}\!\left(\tfrac{QK^\top}{\sqrt{d_k}}\right)V$$

The $\sqrt{d_k}$ scaling prevents softmax from
saturating (flat gradients) at high dimensions.

Every token attends to **all** tokens simultaneously —
O(1) depth vs O(L) for RNNs.
""")

with c3:
    st.markdown(r"""
**Residual Stream**

$$x \leftarrow x + \text{sublayer}(x)$$

The residual stream is the cumulative representation
carried through all layers.  Each layer **adds** to it,
never replaces it — enabling gradient flow across depth.

RMSNorm stabilises the stream before each sublayer.
""")

st.divider()
st.caption(
    "Model: **t5-small** (HuggingFace `transformers`) · "
    "d_model=512 · n_heads=8 · d_kv=64 · d_ff=2048 · 6 encoder layers"
)

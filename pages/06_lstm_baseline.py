import streamlit as st
import numpy as np
import torch
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="6 · LSTM Baseline", layout="wide", page_icon="🔁")

from core.pretrained import load_t5, get_all_hidden_states
from core.scratch_transformer import lstm_sequence
from utils.tokenizer_utils import encode_text
from utils.sample_inputs import SAMPLE_TEXTS

# ── Header ────────────────────────────────────────────────────────────────────
st.title("6 · RNN/LSTM Baseline  —  The Architecture Transformers Replaced")
st.markdown("""
> **Context:** Before transformers (2017), LSTMs were the dominant sequence model.
> Understanding *why* transformers won requires running the same input through both
> and seeing the architectural difference directly.
""")
st.divider()

# ── Input ─────────────────────────────────────────────────────────────────────
sample_key = st.selectbox("Sample text", ["— custom —"] + list(SAMPLE_TEXTS.keys()),
                           key="lstm_sample")
default_txt = SAMPLE_TEXTS.get(sample_key, "The quick brown fox jumps over the lazy dog")
text = st.text_input("Input text", value=default_txt, key="lstm_text")

if not text.strip():
    st.info("Enter text above.")
    st.stop()

tokenizer, model = load_t5()
enc_tok = encode_text(text, tokenizer)
tokens = enc_tok["display_tokens"]

# ── LSTM configuration ────────────────────────────────────────────────────────
st.sidebar.header("LSTM settings")
hidden_size = st.sidebar.selectbox("Hidden size", [64, 128, 256], index=1)
input_size = hidden_size   # we project embeddings down for demo

# Get T5 embeddings for the text
token_ids_t = torch.tensor(enc_tok["display_ids"])
with torch.no_grad():
    embed_full = model.shared(token_ids_t).detach()  # [seq, 512]

# Project embeddings to input_size using a random projection (fixed seed for reproducibility)
rng = np.random.default_rng(seed=0)
proj_matrix = torch.tensor(
    rng.standard_normal((512, input_size)) / np.sqrt(512), dtype=torch.float32
)
X_lstm = embed_full @ proj_matrix   # [seq, input_size]

# Initialise LSTM weights (random but fixed — for demo)
R = np.random.default_rng(seed=42)
scale = 1.0 / np.sqrt(hidden_size)
W_i = torch.tensor(R.standard_normal((4 * hidden_size, input_size)) * scale, dtype=torch.float32)
W_h = torch.tensor(R.standard_normal((4 * hidden_size, hidden_size)) * scale, dtype=torch.float32)
b   = torch.zeros(4 * hidden_size)

# Run LSTM
with torch.no_grad():
    lstm_out = lstm_sequence(X_lstm, W_i, W_h, b, hidden_size)

H  = lstm_out["hidden_states"].detach().numpy()  # [seq, hidden]
C  = lstm_out["cell_states"].detach().numpy()
GI = lstm_out["gates_i"].detach().numpy()
GF = lstm_out["gates_f"].detach().numpy()
GG = lstm_out["gates_g"].detach().numpy()
GO = lstm_out["gates_o"].detach().numpy()

# Get T5 encoder hidden states for comparison
hs_data = get_all_hidden_states(model, tokenizer, text)
T5_hs = hs_data["hidden_states"]   # [7, seq, 512]

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 1: Architecture comparison
# ═════════════════════════════════════════════════════════════════════════════
st.subheader("① Sequential vs Parallel: the Core Difference")

col_l, col_r = st.columns(2)

with col_l:
    st.markdown("""
### LSTM  🔁
```
h₀ → h₁ → h₂ → h₃ → h₄ → h₅ …
```
- Processes tokens **one at a time**, left to right
- Sequence depth = **O(L)** — 10 tokens = 10 serial steps
- Information from token 1 must *propagate* through all intermediate steps
  to influence token 10   — information can decay or vanish
- **Fixed bottleneck**: the hidden state `h` is the only path from past to future
  (hidden_size is a capacity ceiling)
- ✅ Naturally handles variable-length sequences  
- ✅ Memory-efficient  
- ❌ Long-range dependencies are hard: gradient must flow through all steps  
- ❌ Cannot be easily parallelised during training
""")

with col_r:
    st.markdown("""
### Transformer Encoder  ⚡
```
All tokens attend to all tokens — O(1) computation depth
     [T₁ T₂ T₃ T₄ T₅ T₆]
       ↕  ↕  ↕  ↕  ↕  ↕   (full attention matrix)
     [T₁ T₂ T₃ T₄ T₅ T₆]
```
- All tokens processed **in parallel**
- Depth = **O(1)** — 10 or 100 tokens: same number of serial steps
- Any pair of tokens can interact **directly** via attention
- Capacity scales with `d_model × n_heads`, not a fixed bottleneck
- ✅ Captures long-range dependencies easily  
- ✅ Highly parallelisable  
- ❌ Quadratic memory in sequence length: O(L²) attention matrix  
- ❌ No built-in notion of position (added via PE or relative bias)
""")

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 2: LSTM internals
# ═════════════════════════════════════════════════════════════════════════════
st.divider()
st.subheader("② Inside the LSTM: Four Gates")
st.markdown("""
The LSTM's secret is the **cell state `c`** — a "conveyor belt" that runs through
the sequence with only gentle, gated modifications.  Four gates control information flow:
""")

st.latex(r"""
\begin{aligned}
i_t &= \sigma(W_i x_t + W_{hi} h_{t-1} + b_i) & \text{(input gate — what to add)} \\
f_t &= \sigma(W_f x_t + W_{hf} h_{t-1} + b_f) & \text{(forget gate — what to erase)} \\
g_t &= \tanh(W_g x_t + W_{hg} h_{t-1} + b_g) & \text{(cell gate — candidate to add)} \\
o_t &= \sigma(W_o x_t + W_{ho} h_{t-1} + b_o) & \text{(output gate — what to expose)} \\
c_t &= f_t \odot c_{t-1} + i_t \odot g_t \\
h_t &= o_t \odot \tanh(c_t)
\end{aligned}
""")

gate_data = [
    ("Input gate  i_t", GI, "#3B82F6", "How much new info to write"),
    ("Forget gate  f_t", GF, "#EF4444", "How much old info to erase"),
    ("Cell gate  g_t", GG, "#10B981", "Candidate values to add"),
    ("Output gate  o_t", GO, "#8B5CF6", "How much to expose from cell"),
]

fig_gates = make_subplots(
    rows=2, cols=2,
    subplot_titles=[f"{name}  ({desc})" for name, _, _, desc in gate_data],
    vertical_spacing=0.15, horizontal_spacing=0.06,
)

for idx, (name, data, color, desc) in enumerate(gate_data):
    row, col = idx // 2 + 1, idx % 2 + 1
    show_scale = idx == 0
    cs = "Blues" if color in ["#3B82F6", "#8B5CF6"] else \
         "Reds" if color == "#EF4444" else "Greens"
    fig_gates.add_trace(go.Heatmap(
        z=data[:, :32].T,     # first 32 hidden dims
        x=tokens,
        y=[f"h{i}" for i in range(32)],
        colorscale=cs, zmin=0, zmax=1,
        showscale=show_scale,
    ), row=row, col=col)

fig_gates.update_layout(
    height=560,
    title=f"Gate activations across sequence  (first 32 of {hidden_size} hidden dims)",
    margin=dict(l=60, r=30, t=80, b=40),
)
st.plotly_chart(fig_gates, use_container_width=True)

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 3: LSTM hidden state evolution
# ═════════════════════════════════════════════════════════════════════════════
st.divider()
st.subheader("③ LSTM Hidden State  vs  Transformer Representations")

col_hidden1, col_hidden2 = st.columns(2)

with col_hidden1:
    st.markdown(f"**LSTM hidden state  h_t  `[{len(tokens)} × {hidden_size}]`** (first 32 dims)")
    fig_h = go.Figure(go.Heatmap(
        z=H[:, :32], y=tokens,
        x=[f"h{i}" for i in range(32)],
        colorscale="RdBu_r", zmid=0,
        colorbar=dict(thickness=10),
    ))
    fig_h.update_layout(
        height=max(280, 38 * len(tokens) + 80),
        yaxis_autorange="reversed",
        margin=dict(l=60, r=20, t=30, b=30),
    )
    st.plotly_chart(fig_h, use_container_width=True)

with col_hidden2:
    st.markdown("**Transformer (T5 layer 3 hidden state)  `[seq × 512]`** (first 32 dims)")
    fig_t5 = go.Figure(go.Heatmap(
        z=T5_hs[3, :len(tokens), :32], y=tokens,
        x=[f"d{i}" for i in range(32)],
        colorscale="RdBu_r", zmid=0,
        colorbar=dict(thickness=10),
    ))
    fig_t5.update_layout(
        height=max(280, 38 * len(tokens) + 80),
        yaxis_autorange="reversed",
        margin=dict(l=60, r=20, t=30, b=30),
    )
    st.plotly_chart(fig_t5, use_container_width=True)

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 4: The long-range problem
# ═════════════════════════════════════════════════════════════════════════════
st.divider()
st.subheader("④ The Long-Range Dependency Problem")

st.markdown("""
How much information from the **first token** survives in each subsequent hidden state?
We approximate this by tracking the cosine similarity between `h_0` and `h_t`.
""")

if H.shape[0] > 1:
    h0 = H[0] / (np.linalg.norm(H[0]) + 1e-9)
    cosines_lstm = [float(np.dot(h0, H[t] / (np.linalg.norm(H[t]) + 1e-9)))
                    for t in range(len(tokens))]

    # T5 layer 3: cosine similarity of first token with all others
    t5_layer = T5_hs[3, :len(tokens), :]
    v0 = t5_layer[0] / (np.linalg.norm(t5_layer[0]) + 1e-9)
    cosines_t5 = [float(np.dot(v0, t5_layer[t] / (np.linalg.norm(t5_layer[t]) + 1e-9)))
                  for t in range(len(tokens))]

    fig_lr = go.Figure()
    fig_lr.add_trace(go.Scatter(
        x=tokens, y=cosines_lstm, mode="lines+markers",
        name="LSTM: cosim(h₀, hₜ)",
        line=dict(color="#EF4444", width=2),
        marker=dict(size=8),
    ))
    fig_lr.add_trace(go.Scatter(
        x=tokens, y=cosines_t5, mode="lines+markers",
        name="Transformer (L3): cosim(tok₀, tokₜ)",
        line=dict(color="#3B82F6", width=2),
        marker=dict(size=8),
    ))
    fig_lr.update_layout(
        title="Cosine similarity with first token — does early information persist?",
        xaxis_title="Token",
        yaxis_title="Cosine similarity with first token",
        height=380,
        margin=dict(l=55, r=30, t=55, b=60),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig_lr, use_container_width=True)
    st.caption(
        "LSTM hidden states tend to rapidly shift focus to recent tokens. "
        "The transformer's attention mechanism keeps all pair-wise relationships active."
    )

# ═════════════════════════════════════════════════════════════════════════════
# Summary card
# ═════════════════════════════════════════════════════════════════════════════
st.divider()
st.subheader("⑤ Why Did Transformers Win?")
st.success("""
**Summary: transformers vs. LSTMs**

| Property | LSTM | Transformer |
|----------|------|-------------|
| Long-range dependencies | Difficult (gradient decay) | Easy (direct attention) |
| Parallelism during training | None (sequential) | Full |
| Computation depth (in L) | O(L) | O(1) |
| Inductive bias | Strong sequential prior | Minimal (anything can attend to anything) |
| Interpretability | Opaque gates | Inspectable attention weights |
| Memory (sequence) | O(L) | O(L²) — the main cost |

The key moment: in 2018–2019, GPU memory became large enough that the O(L²) attention
matrix stopped being a blocker for typical NLP sequence lengths (< 512 tokens).
At that point, transformers' training parallelism and better gradient flow made them
strictly superior for most tasks.
""")

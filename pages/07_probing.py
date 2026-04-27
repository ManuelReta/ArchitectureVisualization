import streamlit as st
import numpy as np

st.set_page_config(page_title="7 · Probing Hidden States", layout="wide", page_icon="🔬")

from core.pretrained import load_t5, get_hidden_states_for_sentences
from utils.tokenizer_utils import get_token_pos_labels
from utils.sample_inputs import LABELED_SENTENCES
from viz.probing_viz import plot_probe_accuracy, plot_per_class_accuracy, plot_probe_accuracy_heatmap

# ── Header ────────────────────────────────────────────────────────────────────
st.title("7 · Probing Hidden States  —  What Does Each Layer Know?")
st.markdown("""
> **The classic interpretability experiment.**
>
> If we train a simple linear classifier on the hidden state of layer *k*
> and it can predict the part-of-speech (POS) tag of each token,
> then that information is **linearly encoded** at layer *k*.
>
> Tracking accuracy across all layers reveals a depth-feature curve:
> early layers know surface properties; mid-layers know syntax;
> deep layers know semantics.
""")
st.divider()

# ── Dataset overview ──────────────────────────────────────────────────────────
with st.expander("📊 Built-in labeled dataset  (25 sentences with POS tags)"):
    for i, sent in enumerate(LABELED_SENTENCES):
        words = sent["words"]
        tags  = sent["pos"]
        st.markdown(
            f"**{i+1}.** " +
            "  ".join(
                f"`{w}` <span style='color:#6B7280;font-size:0.8em'>{t}</span>"
                for w, t in zip(words, tags)
            ),
            unsafe_allow_html=True,
        )

tokenizer, model = load_t5()

# ── Build probing dataset ─────────────────────────────────────────────────────
st.subheader("① Extracting Hidden States from All Layers")

with st.spinner("Running T5-small on all 25 sentences …  (cached after first run)"):
    sentence_texts = tuple(" ".join(s["words"]) for s in LABELED_SENTENCES)
    hs_list = get_hidden_states_for_sentences(model, tokenizer, sentence_texts)

# Align POS labels to subword tokens
all_features = {layer_i: [] for layer_i in range(7)}  # 0..6 (embed + 6 layers)
all_labels   = []

for sent_idx, (sent, hs_data) in enumerate(zip(LABELED_SENTENCES, hs_list)):
    label_info = get_token_pos_labels(sent["words"], sent["pos"], tokenizer)
    tok_labels = label_info["token_labels"]   # one per subword token
    is_first   = label_info["is_word_start"]

    hs = hs_data["hidden_states"]   # [7, seq_with_eos, 512]
    actual_seq = hs.shape[1]

    # Use only the first subword token of each word for alignment
    for tok_idx in range(min(len(tok_labels), actual_seq)):
        if not is_first[tok_idx]:
            continue
        all_labels.append(tok_labels[tok_idx])
        for layer_i in range(hs.shape[0]):
            all_features[layer_i].append(hs[layer_i, tok_idx, :])  # [512]

X_per_layer = {k: np.array(all_features[k]) for k in range(7)}  # [n_samples, 512]
y = np.array(all_labels)

n_samples = len(y)
st.success(f"Probing dataset: **{n_samples} token samples** across 25 sentences.")

col_ds1, col_ds2 = st.columns(2)
unique_tags, tag_counts = np.unique(y, return_counts=True)
with col_ds1:
    st.markdown("**Class distribution:**")
    for tag, cnt in zip(unique_tags, tag_counts):
        pct = cnt / n_samples * 100
        st.markdown(f"- `{tag}`: {cnt} samples ({pct:.0f}%)")
with col_ds2:
    st.info(
        f"**{len(unique_tags)} POS classes** detected in dataset.\n\n"
        "A random baseline accuracy would be ~"
        f"{100/len(unique_tags):.0f}%.",
    )

# ── Probing classifiers ───────────────────────────────────────────────────────
st.divider()
st.subheader("② Training Linear Probes  (LogisticRegression per layer)")
st.markdown("""
For each of the 7 representation depths (embedding + 6 encoder layers), we train a
**logistic regression** on the token vectors.  80% of samples for training, 20% held out.

*Why logistic regression?*  A non-linear probe (e.g. MLP) could memorise the task regardless
of the representation quality.  A **linear** probe measures only what is already *linearly
decodable* from the hidden state — a stricter test of what the layer encodes.
""")

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix

le = LabelEncoder().fit(y)
y_enc = le.transform(y)

layer_names = ["Embed"] + [f"Layer {i}" for i in range(1, 7)]
accuracies  = []
per_class_accs = []  # [n_layers, n_classes]

progress_bar = st.progress(0, text="Training probes …")

for layer_i in range(7):
    X = X_per_layer[layer_i]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y_enc, test_size=0.2, random_state=42, stratify=y_enc)

    clf = LogisticRegression(max_iter=500, C=1.0, random_state=42)
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_te)

    acc = accuracy_score(y_te, y_pred)
    accuracies.append(float(acc))

    # Per-class accuracy
    cm = confusion_matrix(y_te, y_pred, labels=list(range(len(le.classes_))))
    with np.errstate(divide="ignore", invalid="ignore"):
        per_class = np.where(cm.sum(axis=1) > 0,
                             cm.diagonal() / cm.sum(axis=1), 0.0)
    per_class_accs.append(per_class.tolist())

    progress_bar.progress((layer_i + 1) / 7, text=f"Layer {layer_i} done …")

progress_bar.empty()

# ── Results ───────────────────────────────────────────────────────────────────
st.divider()
st.subheader("③ Probe Accuracy by Layer")
fig_acc = plot_probe_accuracy(accuracies, layer_names, task_name="POS Tagging")
st.plotly_chart(fig_acc, use_container_width=True)

peak_layer = layer_names[int(np.argmax(accuracies))]
st.markdown(f"""
**Peak accuracy** reached at **{peak_layer}** ({max(accuracies):.1%}).
Baseline (random) would be ~ {100/len(le.classes_):.0f}%.
""")

with st.expander("🔍  Interpreting the accuracy curve"):
    st.markdown("""
**Expected pattern for a 6-layer model (like T5-small):**

- **Layer 0 (embeddings)** — moderate accuracy: the embedding matrix has learned
  word-level statistics, so some POS signal exists already.
- **Layers 1–2** — accuracy rises: the encoder adds syntactic context.
  'The' next to a noun is easier to classify as DET when neighbors are visible.
- **Layers 3–4** — typically peak: full syntactic structure is encoded.
- **Layers 5–6** — may plateau or slightly drop: the top layers are tuned
  to the downstream *task* (masked language modelling) which requires semantic
  understanding, possibly *less* surface syntax signal.

This U-shape or rise-plateau pattern is robust across many probing studies
(Tenney et al. 2019, Jawahar et al. 2019).
""")

# ── Per-class breakdown ───────────────────────────────────────────────────────
st.divider()
st.subheader("④ Per-Class Accuracy at a Selected Layer")
selected_layer = st.selectbox(
    "Inspect layer", range(7),
    format_func=lambda i: layer_names[i],
    index=int(np.argmax(accuracies)),
    key="probe_layer_sel",
)
fig_class = plot_per_class_accuracy(
    per_class_accs[selected_layer],
    list(le.classes_),
    layer_names[selected_layer],
)
st.plotly_chart(fig_class, use_container_width=True)
st.caption(
    "Classes with high accuracy are 'easy' for this layer's representation. "
    "Classes near 0% are 'hard' — either rarely appear or not linearly decodable at this depth."
)

# ── Full heatmap ──────────────────────────────────────────────────────────────
st.divider()
st.subheader("⑤ Full Accuracy Map: Class × Layer")
st.markdown("Which POS tags are learned early? Which require deeper layers?")

all_class_accs = np.array(per_class_accs).T   # [n_classes, n_layers]
fig_heat = plot_probe_accuracy_heatmap(all_class_accs, layer_names, list(le.classes_))
st.plotly_chart(fig_heat, use_container_width=True)

with st.expander("🔍  Typical class findings (from NLP probing literature)"):
    st.markdown("""
| POS Class | Typical finding |
|-----------|----------------|
| `DET`     | Easy even at layer 0 — determiners co-occur with nouns in fixed patterns |
| `PRON`    | Moderate — depends on coreference context |
| `VERB`    | Medium — requires sentence structure to distinguish from nominals |
| `ADJ`     | Often learned mid-depth — requires noun context |
| `NUM`     | Usually easy — numerals have strong surface cues |
| `EOS`     | Should be near 100% at all layers — unique identity |

Actual results will vary with this small dataset (25 sentences) — treat them as
directional indicators, not rigorous benchmarks.
""")

# ── Phase 8 reminder ─────────────────────────────────────────────────────────
st.divider()
st.info("""
📌 **Phase 8 — Decoder (coming next)**

This app covers the encoder only.  The decoder extends the architecture with:
- **Masked self-attention** — queries can only attend to earlier positions (causal mask)
- **Cross-attention** — Q comes from the decoder, K/V come from the encoder output
  (this is where the encoder and decoder "talk to each other")

T5-small is a full encoder-decoder model, so all the pretrained decoder weights
are already downloaded.  Phase 8 will reuse this infrastructure.
""")

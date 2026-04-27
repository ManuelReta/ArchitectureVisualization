# Interactive Architecture Visualizer

An interactive, step-by-step visual exploration of sequence modelling architectures — Transformers, Mamba SSM, Mamba-2 SSD, and Mamba-3.

Every operation is implemented as **raw PyTorch tensor math** with no black-box `nn.Module` calls, and weight matrices are extracted from real pretrained models so you see what trained networks actually compute.

## Pages

| # | Page | Model | What you explore |
|---|------|-------|-----------------|
| 01 | Embeddings | T5-small | Token lookup, sinusoidal PE, cosine similarity, polysemy, bucketing |
| 02 | Scaled Attention | T5-small | 5-step formula slider with real W_Q/K/V weights |
| 03 | Multi-Head Attention | T5-small | All 8 heads, entropy, W_O concatenation |
| 04 | Encoder Block | T5-small | RMSNorm → MHA → Add → FFN → Add, residual magnitudes, FFN sparsity |
| 05 | Encoder Stack | T5-small | PCA per layer, L2 evolution, CKA similarity, residual stream |
| 06 | LSTM Baseline | T5-small | Gate heatmaps, long-range memory, why transformers won |
| 07 | Linear Probing | T5-small | POS probes per layer, accuracy curve, 10-class heatmap |
| 08 | Mamba SSM | Mamba-130m* | S4/S6 discretisation, selective mechanism, recurrent computation |
| 09 | Mamba-2 SSD | Mamba-130m* | SSD matrix formulation, semiseparable structure, attention equivalence |
| 10 | Mamba-3 | — | Complex eigenvalues, trapezoidal discretisation, MIMO state updates |

\* Mamba-130m is optional — pages 08 and 09 fall back to illustrative random weights if the model is unavailable.

## Setup

**1. Clone the repository**
```bash
git clone https://github.com/<your-username>/ArchitectureVisualization.git
cd ArchitectureVisualization
```

**2. Create and activate a virtual environment**
```bash
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Pre-download models** *(recommended — avoids downloading mid-session)*
```bash
bash download_models.sh
```
This caches T5-small (~242 MB, required) and Mamba-130m (~350 MB, optional). CUDA is not required — both models run on CPU. See [Model Downloads](#model-downloads) for details.

**5. Launch the app**
```bash
streamlit run app.py
```
Open http://localhost:8501.

## Model Downloads

Models are loaded from [HuggingFace Hub](https://huggingface.co) and cached locally on first use. You never need to manually place weight files.

| Model | Size | Required | HuggingFace ID |
|-------|------|----------|----------------|
| T5-small | ~242 MB | Yes (pages 01–07) | `t5-small` |
| Mamba-130m | ~350 MB | No (pages 08–09) | `state-spaces/mamba-130m` |

**Using the script (recommended):**
```bash
bash download_models.sh
```
The script checks your environment, downloads both models, and reports any failures gracefully.

**Manual fallback** — if you only need T5-small:
```python
from transformers import AutoTokenizer, T5EncoderModel
AutoTokenizer.from_pretrained("t5-small")
T5EncoderModel.from_pretrained("t5-small")
```

## Project structure

```
ArchitectureVisualization/
├── app.py                         Home page + concept reference
├── requirements.txt
├── download_models.sh             Pre-download HuggingFace model cache
│
├── core/
│   ├── scratch_transformer.py     Transformer ops as raw PyTorch tensors
│   ├── scratch_ssm.py             S4/S6/Selective SSM implementations
│   ├── scratch_ssd.py             Mamba-2 / SSD matrix formulation
│   ├── scratch_mamba3.py          Mamba-3 complex-eigenvalue extensions
│   └── pretrained.py              HuggingFace model loader + weight extractor
│
├── viz/
│   ├── attention_viz.py           Attention step-through, all-heads grid, entropy
│   ├── embedding_viz.py           Embedding heatmap, PE sine waves, PCA, polysemy
│   ├── layer_viz.py               PCA/layer, L2 norms, CKA, residual stream
│   ├── probing_viz.py             Probe accuracy charts, class heatmaps
│   ├── ssm_viz.py                 SSM/Mamba-1 plots
│   ├── ssd_viz.py                 Mamba-2 SSD plots
│   └── mamba3_viz.py              Mamba-3 complex-eigenvalue plots
│
├── utils/
│   ├── sample_inputs.py           25 POS-labeled sentences + sample presets
│   └── tokenizer_utils.py         Text/timeseries tokenisation helpers
│
└── pages/
    ├── 01_embeddings.py
    ├── 02_scaled_attention.py
    ├── 03_multihead_attention.py
    ├── 04_encoder_block.py
    ├── 05_encoder_stack.py
    ├── 06_lstm_baseline.py
    ├── 07_probing.py
    ├── 08_mamba_ssm.py
    ├── 09_mamba2_ssd.py
    └── 10_mamba3.py
```

## References

Papers linked below — PDFs are not bundled in this repository.

- **Attention Is All You Need** — Vaswani et al., 2017  
  https://arxiv.org/abs/1706.03762

- **Mamba: Linear-Time Sequence Modeling with Selective State Spaces** — Gu & Dao, 2023  
  https://arxiv.org/abs/2312.00752

- **Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality** — Dao & Gu, 2024  
  https://arxiv.org/abs/2405.21060

- **Mamba-3** — 2025  
  https://arxiv.org/abs/2603.15569

## Dependencies

```
streamlit>=1.36.0
torch>=2.1.0
transformers>=4.40.0
huggingface_hub>=0.23.0
plotly>=5.20.0
numpy>=1.24.0
scikit-learn>=1.3.0
sentencepiece>=0.1.99
```

## Pages overview

### 1 · Embeddings
- **Text path**: T5's SentencePiece subword tokenisation → 32 128-entry lookup table
- **Time series path**: continuous values bucketed into `n_bins` equal-width bins → same pipeline
- Cosine similarity matrix between tokens in embedding space
- Sinusoidal positional encoding visualised as waves + heatmap
- What gets lost: polysemy (same embedding for "bank" in two contexts), OOV/subword splitting, bucketing precision loss

### 2 · Scaled Dot-Product Attention
- Formula: `Attention(Q,K,V) = softmax(QKᵀ / √d_k) V`
- Step-through slider pauses at each of 5 operations: projections → QKᵀ → scale → softmax → ×V
- Uses T5's actual extracted W_Q, W_K, W_V weights — outputs match T5's forward pass
- Per-token attention distribution inspector

### 3 · Multi-Head Attention
- All 8 heads displayed simultaneously as a heatmap grid
- Head entropy chart (diffuse vs focused attention)
- Individual head drilldown with strongest attention links
- Concatenation + W_O projection visualised

### 4 · Encoder Block
- Full block diagram: RMSNorm → MHA → Add → RMSNorm → FFN → Add
- Residual connection: shows how much attention contributes vs the bypass
- FFN 4× expansion: pre/post-ReLU sparsity heatmaps
- Block input vs output delta per token

### 5 · Encoder Stack (why stacking works)
- PCA scatter per layer: watch tokens separate as depth increases
- L2 norm evolution across all 6 layers
- Representation delta: which layer changed things most
- CKA similarity matrix: identifies redundant vs novel layers
- Residual stream for a single selected token

### 6 · LSTM Baseline
- Minimal LSTM implemented from raw PyTorch tensors
- Gate activation heatmaps (input / forget / cell / output)
- Long-range memory test: cosine similarity of first token across sequence
- Side-by-side comparison with T5 layer 3 hidden states
- "Why transformers won" summary table

### 7 · Deep Probing
- 25 built-in POS-labeled sentences (noun/verb/adj/adv/det/adp/pron/conj/num/eos)
- T5 hidden states extracted for all 7 depths (embedding + 6 layers)
- `sklearn` LogisticRegression trained per layer, 80/20 split
- Accuracy-by-layer chart (expected: rises mid-layers, plateaus at top)
- Per-class accuracy and full class×layer heatmap

## Key design decisions

| Decision | Choice | Reason |
|----------|--------|--------|
| UI framework | Streamlit | Python-native, interactive, no frontend code |
| Plots | Plotly | Works natively in Streamlit, interactive heatmaps |
| Weight source | T5-small extracted directly | Scratch ops produce T5-identical outputs — verifiable |
| Time series tokenisation | Equal-width bucketing → token ID | Same embedding pipeline as text, loss is explicit |
| Probing labels | Built-in 25-sentence dataset | No external download, enough to see the accuracy curve |
| LSTM | From-scratch PyTorch tensors | Consistent style with transformer; every gate visible |
| Pretrained model | T5-small (6 layers, 512 dim) | Fast on CPU, full encoder-decoder so decoder phase is seeded |
| Mamba-130m | Optional via HuggingFace fallback | Pages 08–09 remain usable without it |

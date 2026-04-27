"""
T5-small model loading, weight extraction, and hidden-state extraction.

All loading is cached with Streamlit's @st.cache_resource so the model
is downloaded and initialised once per server process regardless of which
page calls load_t5().

T5-small encoder architecture
──────────────────────────────
  d_model  = 512
  n_heads  = 8
  d_kv     = 64   (key/value dim per head)
  d_ff     = 2048
  n_layers = 6

Weight matrix shapes (nn.Linear stores [out, in])
──────────────────────────────────────────────────
  W_q, W_k, W_v : [n_heads * d_kv, d_model] = [512, 512]
  W_o           : [d_model, n_heads * d_kv]  = [512, 512]
  W_in (FFN)    : [d_ff, d_model]            = [2048, 512]
  W_out (FFN)   : [d_model, d_ff]            = [512, 2048]
  ln_attn, ln_ffn: [d_model]                 = [512]
"""

import os
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import streamlit as st

MODEL_NAME = "t5-small"


@st.cache_resource(show_spinner="Downloading T5-small … (first run only)")
def load_t5():
    """
    Load and cache T5EncoderModel + tokenizer.
    Returns (tokenizer, model) — model is in eval mode, no gradients.
    """
    from transformers import AutoTokenizer, T5EncoderModel
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = T5EncoderModel.from_pretrained(MODEL_NAME)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tokenizer, model


# ── Weight Extraction ───────────────────────────────────────────────────────

def extract_layer_weights(model, layer_idx: int) -> dict:
    """
    Return all trainable tensors for one encoder block as plain detached tensors.
    Compatible with encoder_layer() in scratch_transformer.py.

    Extra metadata keys:  n_heads, d_kv, d_model, d_ff, layer_idx
    """
    block = model.encoder.block[layer_idx]
    sa = block.layer[0].SelfAttention
    ffn = block.layer[1].DenseReluDense

    return {
        # Attention
        "W_q":    sa.q.weight.detach(),     # [n_heads*d_kv, d_model]
        "W_k":    sa.k.weight.detach(),
        "W_v":    sa.v.weight.detach(),
        "W_o":    sa.o.weight.detach(),     # [d_model, n_heads*d_kv]
        # FFN
        "W_in":   ffn.wi.weight.detach(),   # [d_ff, d_model]
        "W_out":  ffn.wo.weight.detach(),   # [d_model, d_ff]
        # Layer norms (RMSNorm — scale only, no bias)
        "ln_attn": block.layer[0].layer_norm.weight.detach(),  # [d_model]
        "ln_ffn":  block.layer[1].layer_norm.weight.detach(),
        # Metadata
        "n_heads":  sa.n_heads,
        "d_kv":     sa.key_value_proj_dim,
        "d_model":  sa.q.weight.shape[1],
        "d_ff":     ffn.wi.weight.shape[0],
        "layer_idx": layer_idx,
    }


def extract_all_layer_weights(model) -> list:
    """Extract weights for every encoder layer. Returns list[dict]."""
    return [extract_layer_weights(model, i) for i in range(len(model.encoder.block))]


def get_embedding_matrix(model) -> torch.Tensor:
    """Full token embedding lookup table [vocab_size, d_model]."""
    return model.shared.weight.detach()


def get_input_embeddings(model, token_ids: torch.Tensor) -> torch.Tensor:
    """Raw token embeddings for given token IDs — before any encoder block."""
    with torch.no_grad():
        return model.shared(token_ids).detach()


# ── Inference & Hidden States ───────────────────────────────────────────────

@st.cache_data(show_spinner="Running T5 encoder …")
@st.cache_resource(show_spinner="Downloading mamba-130m … (optional, first run only)")
def load_mamba1():
    """
    Optionally load state-spaces/mamba-130m from HuggingFace.

    Extracts the learned Δ bias and A_log parameters from the first block,
    which together determine the per-channel memory decay profile — i.e.,
    how long each state dimension retains information.

    Falls back gracefully to random weights that reproduce the approximate
    parameter range of a trained model (N=16, d_inner=1536, 24 layers)
    if the model cannot be downloaded (no internet, CUDA unavailable, etc.).

    Returns dict:
        A_bar_vals : (d_inner,)  exp(-exp(A_log) * dt_base)  — decay per channel
        dt_bias    : (d_inner,)  raw Δ bias values (pre-softplus)
        source     : "pretrained" | "random"
        model_id   : str  — e.g. "state-spaces/mamba-130m"
        d_inner    : int  — number of channels (1536 for mamba-130m)
    """
    try:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            "state-spaces/mamba-130m",
            trust_remote_code=True,
            torch_dtype=torch.float32,
        )
        model.eval()
        # Navigate to the first block's mixer
        mixer = model.backbone.layers[0].mixer
        A_log   = mixer.A_log.detach().float()         # (d_inner, d_state)
        dt_bias = mixer.dt_proj.bias.detach().float()  # (d_inner,)

        # Compute "resting" A_bar: exp(-exp(A_log) * softplus(dt_bias))
        # (what the decay looks like when x ≈ 0, i.e., only the bias drives Δ)
        A_neg   = -torch.exp(A_log)                    # (d_inner, d_state)
        dt_base = torch.nn.functional.softplus(dt_bias)  # (d_inner,)
        A_bar   = torch.exp(A_neg * dt_base.unsqueeze(-1))  # (d_inner, d_state)
        A_bar_mean = A_bar.mean(dim=-1)                # (d_inner,) — avg over state dims

        return {
            "A_bar_vals": A_bar_mean,
            "dt_bias":    dt_bias,
            "source":     "pretrained",
            "model_id":   "state-spaces/mamba-130m",
            "d_inner":    A_bar_mean.shape[0],
        }
    except Exception as exc:
        # Fallback: random weights matching mamba-130m approximate structure
        rng = torch.Generator()
        rng.manual_seed(0)
        d_inner = 1536
        # A_bar: bimodal — some channels near 1 (long memory), some near 0 (local)
        A_bar_vals = torch.cat([
            0.85 + 0.14 * torch.rand(d_inner // 2, generator=rng),
            0.02 + 0.30 * torch.rand(d_inner // 2, generator=rng),
        ])
        # dt_bias: similar range to pretrained (~N(−4, 1))
        dt_bias = torch.randn(d_inner, generator=rng) * 1.0 - 4.0
        return {
            "A_bar_vals": A_bar_vals,
            "dt_bias":    dt_bias,
            "source":     f"random  [{type(exc).__name__}]",
            "model_id":   "state-spaces/mamba-130m  (unavailable)",
            "d_inner":    d_inner,
        }


@st.cache_data(show_spinner="Running T5 encoder …")
def get_all_hidden_states(_model, _tokenizer, text: str) -> dict:
    """
    Run the full T5 encoder on *text* and return hidden states from all layers.

    Parameters prefixed with _ are excluded from Streamlit's hash (unhashable).

    Returns dict:
        tokens         list[str]         subword token strings (incl. </s>)
        token_ids      list[int]
        hidden_states  np.ndarray        shape [n_layers+1, seq_len, d_model]
                         index 0  = raw token embeddings
                         index k  = output of encoder block k  (k = 1..6)
    """
    enc = _tokenizer(text, return_tensors="pt")
    token_ids = enc["input_ids"][0]
    tokens = _tokenizer.convert_ids_to_tokens(token_ids)

    with torch.no_grad():
        out = _model(
            input_ids=enc["input_ids"],
            output_hidden_states=True,
            return_dict=True,
        )

    # hidden_states: tuple of (n_layers+1) tensors, each [1, seq, d_model]
    hs = np.stack([h[0].numpy() for h in out.hidden_states])  # [7, seq, 512]

    return {
        "tokens": list(tokens),
        "token_ids": token_ids.tolist(),
        "hidden_states": hs,               # [n_layers+1, seq_len, d_model]
    }


@st.cache_data(show_spinner="Extracting hidden states for probing dataset …")
def get_hidden_states_for_sentences(_model, _tokenizer, sentences: tuple) -> list:
    """
    Run T5 encoder on a list/tuple of sentence strings.
    Returns list of hidden-state dicts (one per sentence).
    Used by the probing page to avoid re-running on every interaction.
    """
    return [get_all_hidden_states(_model, _tokenizer, s) for s in sentences]

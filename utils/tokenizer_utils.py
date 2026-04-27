"""
Tokenization helpers for both text (T5/SentencePiece) and time series (bucketing).
All functions return dictionaries for easy unpacking into visualization code.
"""

import numpy as np
from typing import List, Tuple


# ---------------------------------------------------------------------------
# Text tokenization
# ---------------------------------------------------------------------------

def encode_text(text: str, tokenizer) -> dict:
    """
    Tokenize text with a T5-compatible tokenizer.

    Returns dict:
        tokens       - list[str]  subword token strings (includes </s>)
        token_ids    - list[int]  corresponding vocabulary IDs
        display_tokens - list[str]  tokens with </s> removed for display
        display_ids    - list[int]
    """
    encoding = tokenizer(text, return_tensors="pt")
    token_ids = encoding["input_ids"][0].tolist()
    tokens = tokenizer.convert_ids_to_tokens(token_ids)

    # Keep EOS for internal use but provide a "display" list without it
    if tokens and tokens[-1] == "</s>":
        display_tokens = tokens[:-1]
        display_ids = token_ids[:-1]
    else:
        display_tokens = tokens[:]
        display_ids = token_ids[:]

    return {
        "tokens": tokens,
        "token_ids": token_ids,
        "display_tokens": display_tokens,
        "display_ids": display_ids,
    }


def get_token_pos_labels(words: List[str], pos_tags: List[str], tokenizer) -> dict:
    """
    Align word-level POS tags to subword token level.
    Each subword token inherits its parent word's POS tag.
    The EOS token </s> gets the "EOS" label.

    Strategy: first subword of each word = that word's POS.
    SentencePiece marks word-starts with the ▁ (U+2581) prefix.

    Returns dict:
        token_labels     - list[str]  POS label per token (including EOS)
        is_word_start    - list[bool] True for the first subword of each word
        tokens           - list[str]  subword token strings
    """
    token_labels = []
    is_word_start = []
    all_tokens = []

    for word, pos in zip(words, pos_tags):
        # Tokenize with leading space so SentencePiece adds the ▁ prefix
        word_toks = tokenizer.tokenize(" " + word)
        if not word_toks:
            word_toks = tokenizer.tokenize(word)
        for i, tok in enumerate(word_toks):
            token_labels.append(pos)
            is_word_start.append(i == 0)
            all_tokens.append(tok)

    # EOS token
    token_labels.append("EOS")
    is_word_start.append(True)
    all_tokens.append("</s>")

    return {
        "token_labels": token_labels,
        "is_word_start": is_word_start,
        "tokens": all_tokens,
    }


# ---------------------------------------------------------------------------
# Time series tokenization
# ---------------------------------------------------------------------------

def encode_timeseries(values: List[float], n_bins: int = 50) -> dict:
    """
    Bucketize a numeric sequence into discrete token IDs.

    Each value is assigned to one of n_bins equal-width bins covering
    [min(values), max(values)].  The bucket ID is analogous to a word's
    token ID — it indexes into a learned embedding table.

    Returns dict:
        bucket_ids      - list[int]   token ID for each timestep  (0..n_bins-1)
        bucket_labels   - list[str]   human-readable bin range labels
        bucket_centers  - np.ndarray  center value of each bin
        bins            - np.ndarray  bin edge positions (length n_bins+1)
        token_labels    - list[str]   "t{pos}:B{id}" display labels
        reconstructed   - np.ndarray  values recovered from bucket centers
        precision_loss  - float       mean absolute reconstruction error
        bin_width       - float       width of a single bucket
        n_bins          - int         vocabulary size used
    """
    arr = np.array(values, dtype=float)

    if arr.size == 0:
        raise ValueError("values must be non-empty")

    vmin, vmax = float(arr.min()), float(arr.max())
    if vmin == vmax:
        # All values identical — give a tiny range to avoid degenerate bins
        vmin -= 0.5
        vmax += 0.5

    bins = np.linspace(vmin, vmax, n_bins + 1)
    bucket_ids = np.digitize(arr, bins[1:-1])        # result in [0, n_bins-1]
    bucket_ids = np.clip(bucket_ids, 0, n_bins - 1)
    bucket_centers = (bins[:-1] + bins[1:]) / 2.0

    reconstructed = bucket_centers[bucket_ids]
    precision_loss = float(np.mean(np.abs(arr - reconstructed)))

    bucket_labels = [
        f"B{i}: [{bins[i]:.3f}, {bins[i+1]:.3f})" for i in range(n_bins)
    ]
    token_labels = [f"t{i}:B{int(bucket_ids[i])}" for i in range(len(values))]

    return {
        "bucket_ids": bucket_ids.tolist(),
        "token_labels": token_labels,
        "bucket_labels": bucket_labels,
        "bucket_centers": bucket_centers,
        "bins": bins,
        "reconstructed": reconstructed,
        "precision_loss": precision_loss,
        "bin_width": float(bins[1] - bins[0]),
        "n_bins": n_bins,
    }

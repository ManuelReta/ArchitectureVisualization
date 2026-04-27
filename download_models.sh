#!/usr/bin/env bash
# download_models.sh
#
# Pre-populates the HuggingFace model cache so the first `streamlit run`
# starts instantly without downloading mid-session.
#
# Models downloaded:
#   • t5-small             (~242 MB)  — required for pages 01–07
#   • state-spaces/mamba-130m (~350 MB)  — optional; pages 08–09 fall back
#                                          to random weights if unavailable
#
# Usage:
#   bash download_models.sh
#
# Prerequisites:
#   - Python ≥ 3.9 with the project's dependencies installed
#     (pip install -r requirements.txt)
#   - Internet connection
#   - ~600 MB free disk space
#
# CUDA is NOT required — both models run on CPU.

set -euo pipefail

BOLD=$(tput bold 2>/dev/null || echo "")
RESET=$(tput sgr0 2>/dev/null || echo "")
GREEN=$(tput setaf 2 2>/dev/null || echo "")
YELLOW=$(tput setaf 3 2>/dev/null || echo "")
RED=$(tput setaf 1 2>/dev/null || echo "")

info()    { echo "${BOLD}${GREEN}[✓]${RESET} $*"; }
warn()    { echo "${BOLD}${YELLOW}[!]${RESET} $*"; }
error()   { echo "${BOLD}${RED}[✗]${RESET} $*" >&2; }
section() { echo; echo "${BOLD}── $* ──${RESET}"; }

# ── Preflight checks ──────────────────────────────────────────────────────────
section "Preflight"

if ! command -v python3 &>/dev/null && ! command -v python &>/dev/null; then
    error "Python not found. Install Python ≥ 3.9 and try again."
    exit 1
fi

# Prefer python3, fall back to python
PYTHON=$(command -v python3 2>/dev/null || command -v python)
info "Using Python: $($PYTHON --version)"

# Check transformers is importable (i.e. requirements are installed)
if ! $PYTHON -c "import transformers" 2>/dev/null; then
    error "transformers package not found."
    echo "  Run:  pip install -r requirements.txt"
    exit 1
fi
info "Dependencies found."

# ── Download T5-small (required) ──────────────────────────────────────────────
section "Downloading T5-small  (~242 MB, required)"

$PYTHON - <<'EOF'
import os
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from transformers import AutoTokenizer, T5EncoderModel

print("  Fetching tokenizer …")
AutoTokenizer.from_pretrained("t5-small")

print("  Fetching encoder weights …")
T5EncoderModel.from_pretrained("t5-small")

print("  t5-small ready.")
EOF

info "T5-small cached successfully."

# ── Download Mamba-130m (optional) ────────────────────────────────────────────
section "Downloading Mamba-130m  (~350 MB, optional)"
warn "Pages 08 and 09 work without this model (they fall back to random weights)."

MAMBA_OK=0
$PYTHON - <<'EOF' && MAMBA_OK=1 || true
import os
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from transformers import AutoModelForCausalLM, AutoTokenizer

print("  Fetching Mamba-130m tokenizer …")
AutoTokenizer.from_pretrained("state-spaces/mamba-130m")

print("  Fetching Mamba-130m weights …")
AutoModelForCausalLM.from_pretrained(
    "state-spaces/mamba-130m",
    trust_remote_code=True,
)

print("  state-spaces/mamba-130m ready.")
EOF

if [ "$MAMBA_OK" -eq 1 ]; then
    info "Mamba-130m cached successfully."
else
    warn "Mamba-130m download failed (network issue or model unavailable)."
    warn "Pages 08–09 will use random SSM parameters as a fallback — all other pages unaffected."
fi

# ── Done ──────────────────────────────────────────────────────────────────────
section "Done"
info "All available models are cached. You can now run:  streamlit run app.py"
echo

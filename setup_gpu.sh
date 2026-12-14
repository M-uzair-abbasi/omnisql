#!/usr/bin/env bash
# One-time setup on the GPU machine. Safe to re-run: every step skips work already done.
#
#   ./setup_gpu.sh                       # OmniSQL-7B (default)
#   MODEL=seeklhy/OmniSQL-14B ./setup_gpu.sh
#   VLLM_VERSION=0.35.0 ./setup_gpu.sh   # force a vLLM version
#   CPU_ONLY=1 ./setup_gpu.sh            # no GPU: data + scorers only (this is what ./setup_cpu.sh runs)
#
# Needs: an NVIDIA GPU with >= 24 GB for the 7B model, ~50 GB free disk, internet.
# CPU_ONLY=1 needs no GPU and ~25 GB free disk; it is enough to re-score saved predictions.
set -euo pipefail
cd "$(dirname "$0")"

MODEL="${MODEL:-seeklhy/OmniSQL-7B}"
CPU_ONLY="${CPU_ONLY:-0}"
TE="upstream/OmniSQL/train_and_evaluate"
PY=".venv/bin/python"

step() { printf '\n== %s\n' "$*"; }

step "1/7 checking this machine"
if [ "$CPU_ONLY" = 1 ]; then
  echo "CPU-only setup: no GPU check, no vLLM, no model download"
  FREE_GB=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
  echo "free disk here: ${FREE_GB} GB (data 17 GB + Python env ~1 GB + predictions ~1 GB)"
  if [ "$FREE_GB" -lt 25 ]; then
    echo "WARNING: under 25 GB free; the benchmark data alone takes 17 GB."
  fi
else
if ! command -v nvidia-smi >/dev/null; then
  echo "nvidia-smi not found: run this on the GPU machine (with the NVIDIA driver installed)."
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
CUDA_DRIVER=$(nvidia-smi | grep -oE 'CUDA Version: [0-9]+\.[0-9]+' | grep -oE '[0-9]+\.[0-9]+' || echo 0)
echo "driver supports CUDA up to: $CUDA_DRIVER"
FREE_GB=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
echo "free disk here: ${FREE_GB} GB (data 17 GB + model 15 GB + Python env ~12 GB)"
if [ "$FREE_GB" -lt 50 ]; then
  echo "WARNING: under 50 GB free. Set HF_HOME to a bigger disk for the model, or free space."
fi

# vLLM 0.35 (Dec 2026) ships PyTorch built for CUDA 13; 0.11 uses CUDA 12.8; 0.8.5 uses 12.4.
# All three have the same API we use. 0.35 and 0.11 support RTX 50-series GPUs.
if [ -z "${VLLM_VERSION:-}" ]; then
  if awk "BEGIN{exit !($CUDA_DRIVER >= 13.0)}"; then VLLM_VERSION=0.35.0
  elif awk "BEGIN{exit !($CUDA_DRIVER >= 12.8)}"; then VLLM_VERSION=0.11.0
  elif awk "BEGIN{exit !($CUDA_DRIVER >= 12.0)}"; then
    # Older drivers (Kaggle can be one): vLLM 0.8.5 uses PyTorch 2.6, built for CUDA 12.4.
    # It runs on T4s and has the same API; it does NOT support RTX 50-series GPUs.
    VLLM_VERSION=0.8.5
  else
    echo "The NVIDIA driver is too old (needs CUDA 12.x or newer). Update it first."
    exit 1
  fi
fi
echo "using vLLM $VLLM_VERSION"
fi  # end of the GPU-only checks

step "2/7 official OmniSQL code (github.com/RUCKBReasoning/OmniSQL)"
if [ ! -d upstream/OmniSQL/.git ]; then
  git clone --depth 1 https://github.com/RUCKBReasoning/OmniSQL.git upstream/OmniSQL
else
  echo "already cloned"
fi

step "3/7 Python environment (.venv)"
if [ "$CPU_ONLY" = 1 ]; then
  PKGS=(func_timeout tqdm matplotlib nltk sqlparse pandas gdown)
  NEEDED="func_timeout, nltk, sqlparse, pandas, gdown, matplotlib"
else
  PKGS=("vllm==$VLLM_VERSION" func_timeout tqdm matplotlib nltk sqlparse pandas gdown huggingface_hub)
  NEEDED="vllm, func_timeout, nltk, sqlparse, pandas, gdown"
fi
if ! command -v uv >/dev/null; then
  # uv fetches its own Python 3.12, so the machine's Python version stops mattering.
  python3 -m pip install --user --quiet uv 2>/dev/null && export PATH="$HOME/.local/bin:$PATH" || true
fi
if [ ! -x "$PY" ]; then
  if command -v uv >/dev/null; then
    uv venv .venv --python 3.12
  else
    python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))' || {
      echo "Need Python 3.11+ or uv. Install uv with:  pip install --user uv   then re-run."; exit 1; }
    python3 -m venv .venv
  fi
fi
if ! "$PY" -c "import $NEEDED" 2>/dev/null; then
  if command -v uv >/dev/null; then
    uv pip install --python "$PY" "${PKGS[@]}"
  else
    "$PY" -m pip install --upgrade pip
    "$PY" -m pip install "${PKGS[@]}"
  fi
fi
CPU_ONLY="$CPU_ONLY" "$PY" - <<'EOF'
import os
import nltk
for pkg in ("punkt", "punkt_tab"):  # Spider's scorer tokenises SQL with nltk
    nltk.download(pkg, quiet=True)
if os.environ["CPU_ONLY"] != "1":
    import vllm, torch
    print(f"vllm {vllm.__version__}, torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
else:
    print("scoring packages ready")
EOF

step "4/7 benchmark data: only the nine benchmarks (5.4 GB download, 16.6 GB on disk)"
"$PY" -I scripts/remote_zip.py extract --dest "$TE"

step "5/7 Spider test-suite scorer (Google Drive, needed for all Spider benchmarks)"
if [ ! -f "$TE/test_suite_sql_eval/evaluation.py" ]; then
  if ! .venv/bin/gdown 1iNa1WgA9tN_OFna08nq_tHZdXx9Lz2vO -O "$TE/test_suite_sql_eval.zip"; then
    echo "Google Drive refused the download (it rate-limits popular files). Download it in a browser:"
    echo "  https://drive.google.com/file/d/1iNa1WgA9tN_OFna08nq_tHZdXx9Lz2vO/view"
    echo "save it as $TE/test_suite_sql_eval.zip and re-run this script."
    exit 1
  fi
fi
if [ -f "$TE/test_suite_sql_eval.zip" ]; then
  "$PY" -m zipfile -e "$TE/test_suite_sql_eval.zip" "$TE/"
  rm -f "$TE/test_suite_sql_eval.zip"
fi
if [ ! -f "$TE/test_suite_sql_eval/evaluation.py" ]; then
  echo "test_suite_sql_eval/evaluation.py not found after unzipping; check $TE"; exit 1
fi
echo "test-suite scorer ready"

if [ "$CPU_ONLY" = 1 ]; then
  step "6/7 model weights: skipped (CPU-only)"
else
  step "6/7 model weights: $MODEL"
  "$PY" -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL'))"
fi

step "7/7 wiring test with a fake model that copies the answer key (20 questions per benchmark)"
"$PY" -I scripts/run_eval.py all --backend mock-gold --limit 20 --no-warmup

if [ "$CPU_ONLY" = 1 ]; then
  NEXT="./rescore_released.sh            # re-score the authors' released OmniSQL-7B predictions
    ./rescore_released.sh 7B 14B 32B  # all three model sizes"
else
  NEXT="./run_all.sh                 # all nine benchmarks, greedy + majority-of-8 (a few hours)"
fi
cat <<EOF

Setup finished. Expected wiring-test scores: 100 everywhere, except Spider2.0-SQLite = 0
(that benchmark ships reference result tables but no reference SQL, so the fake model has
nothing to copy; the 0 only proves its scorer ran). If that is what you see, run the real thing:

    $NEXT

EOF

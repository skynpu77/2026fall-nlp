#!/usr/bin/env bash
# Run from an on-demand Linux image with CUDA PyTorch already installed.
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_XET=1
export B6_LOCAL_MODEL="$PWD/model"
py=".venv/bin/python"
step="${1:-sample}"
case "$step" in
  setup)
    python -c 'import torch; assert torch.cuda.is_available(), "Use an image with working CUDA PyTorch"; print(torch.__version__, torch.cuda.get_device_name(0))'
    python -m venv --system-site-packages .venv
    "$py" -m pip install -r requirements.txt
    "$py" -m pip freeze > environment.freeze.txt
    "$py" check.py --trainer
    "$py" fetch_model.py
    ;;
  sample)
    "$py" sample.py --count "${2:-64}"
    "$py" diagnose.py
    ;;
  train)
    "$py" train.py --arm "${2:?Choose dr, gated, fixed or grpo}" --steps "${3:-20}"
    ;;
  *)
    echo "Usage: bash pilot.sh setup | sample [4|64|320] | train ARM [STEPS]" >&2
    exit 2
    ;;
esac

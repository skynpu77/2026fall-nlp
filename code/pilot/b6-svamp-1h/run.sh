#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
project="${B6_PROJECT_ROOT:-$PWD/../b6-pilot}"
py="${B6_PYTHON:-$project/.venv/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false
if [[ ! -x "$py" ]]; then
    printf 'Python unavailable: %s. Set B6_PYTHON to the cloned project environment.\n' "$py" >&2
    exit 1
fi
exec "$py" -u evaluate_svamp.py --project-root "$project" "$@"

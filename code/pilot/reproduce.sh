#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")" && pwd)"
pilot="$root/b6-pilot"
py="${B6_PYTHON:-$pilot/.venv/bin/python}"
command="${1:-verify}"
if [[ "$#" -gt 0 ]]; then shift; fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_XET=1
export B6_LOCAL_MODEL="$pilot/model"
export B6_PYTHON="$py"

usage() {
    printf '%s\n' 'Usage: bash reproduce.sh verify|setup|check|train-main|eval-main|eval-svamp|eval-pass8'
}

case "$command" in
    help|-h|--help) usage; exit 0 ;;
    verify) exec python3 "$root/verify_bundle.py" "$@" ;;
    setup) cd "$pilot"; exec bash pilot.sh setup "$@" ;;
    check|train-main|eval-main|eval-svamp|eval-pass8) ;;
    *) usage >&2; exit 2 ;;
esac

if ! command -v "$py" >/dev/null; then
    printf '%s\n' "Python environment unavailable: $py" >&2
    printf '%s\n' 'Run setup or set B6_PYTHON to a Python environment with the pinned dependencies.' >&2
    exit 1
fi

cd "$pilot"
case "$command" in
    check)
        "$py" check.py --trainer
        "$py" "$root/b6-svamp-1h/evaluate_svamp.py" --verify-data
        ;;
    train-main)
        if [[ "$#" -ne 0 ]]; then usage >&2; exit 2; fi
        for job in '41 fixed' '41 gated' '73 gated' '73 fixed' '41 grpo' '41 dr' '73 dr' '73 grpo'; do
            read -r seed arm <<< "$job"
            case "$arm" in
                grpo|dr) directory="runs/b6-baselines48/seed$seed" ;;
                *) directory="runs/cdtrial-expanded48/seed$seed" ;;
            esac
            mkdir -p "$directory"
            out="$directory/$arm"
            if [[ -s "$out/summary.json" && -s "$out/adapter/adapter_model.safetensors" ]]; then
                printf 'Already has a finished checkpoint: %s\n' "$out"
                continue
            fi
            "$py" -u train.py --data data-cdtrial-expanded48 --arm "$arm" \
                --seed "$seed" --cap 2048 --steps 96 --out "$out" | tee "$directory/$arm.reproduce.log"
        done
        ;;
    eval-main) exec "$py" -u eval_b6_final.py "$@" ;;
    eval-svamp)
        cd "$root/b6-svamp-1h"
        exec bash run.sh "$@"
        ;;
    eval-pass8) exec "$py" -u eval_b6_pass8_small.py "$@" ;;
esac

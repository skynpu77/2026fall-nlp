#!/usr/bin/env bash
set -euo pipefail
export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=0
export B6_LOCAL_MODEL="$PWD/model"
while [[ ! -f expanded48-data.exit ]]; do
    sleep 8
done
[[ "$(cat expanded48-data.exit)" == 0 ]]
root=runs/cdtrial-expanded48
for seed in 41 73; do
    if [[ "$seed" == 41 ]]; then
        order=(fixed gated)
    else
        order=(gated fixed)
    fi
    mkdir -p "$root/seed$seed"
    for arm in "${order[@]}"; do
        path="$root/seed$seed/$arm"
        status="$root/seed$seed/$arm.exit"
        if [[ -f "$status" && "$(cat "$status")" == 0 ]]; then
            continue
        fi
        rc=0
        .venv/bin/python -u train.py --data data-cdtrial-expanded48 --arm "$arm" \
            --seed "$seed" --cap 2048 --steps 96 --out "$path" > "$root/seed$seed/$arm.log" 2>&1 || rc=$?
        printf '%s\n' "$rc" > "$status"
        [[ "$rc" == 0 ]]
    done
done
rc=0
.venv/bin/python -u evaluate_expanded48.py > expanded48-eval.log 2>&1 || rc=$?
printf '%s\n' "$rc" > expanded48-eval.exit
exit "$rc"

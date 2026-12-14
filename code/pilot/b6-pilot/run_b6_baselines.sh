#!/usr/bin/env bash
set -euo pipefail
export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=0
export B6_LOCAL_MODEL="$PWD/model"
root=runs/b6-baselines48
for seed in 41 73; do
    if [[ "$seed" == 41 ]]; then
        order=(grpo dr)
    else
        order=(dr grpo)
    fi
    mkdir -p "$root/seed$seed"
    for arm in "${order[@]}"; do
        status="$root/seed$seed/$arm.exit"
        if [[ -f "$status" && "$(cat "$status")" == 0 ]]; then
            continue
        fi
        rc=0
        .venv/bin/python -u train.py --data data-cdtrial-expanded48 --arm "$arm" \
            --seed "$seed" --cap 2048 --steps 96 --out "$root/seed$seed/$arm" > "$root/seed$seed/$arm.log" 2>&1 || rc=$?
        printf '%s\n' "$rc" > "$status"
        [[ "$rc" == 0 ]]
    done
done

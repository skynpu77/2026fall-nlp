# Qwen2.5-7B full B6 rerun (v5, gradient-checkpointed)

This directory contains the latest Qwen2.5-7B-Instruct rerun that was archived locally as `B6-Qwen7B-Full-Results.tar.gz`.

## Included

- pinned model metadata and SHA-256 manifest
- the exact rerun source snapshot used for the first-stage training and hard-256 replication
- frozen inputs and split metadata
- four formal LoRA runs: seeds 41 and 73, gated D and calibrated fixed E
- training telemetry, rollout records, final adapter weights, evaluation shards, coverage checks, and report JSON
- pilot comparison summaries and execution logs

## Intentionally excluded

The original archive is about 2.5GB. This repository copy excludes the multi-gigabyte Qwen base-model weights, the nested old full archive, optimizer states, repeated tokenizer files, and duplicate pilot adapters. The base model is identified by `model/qwen7b.json` and can be fetched from Hugging Face at the pinned revision. The original local archive can be verified with the SHA-256 in `MANIFEST.json`.

## Reproduction notes

The formal runs use Qwen/Qwen2.5-7B-Instruct, LoRA rank 16, 96 updates, 48 frozen training prompts, 8 generations per group, 2048 completion-token cap, seeds 41 and 73, and the same D/E reward definitions as the B6 confirmatory experiment. Start from the repository environment and replace the base-model path with a local snapshot matching `model/qwen7b.json`.

Generated report files are under `formal/first/run/report/` and `formal/hard256/run/report/`. The independent 256-question report is `formal/hard256/run/report/independent_256.json`.

Source archive SHA-256: `5adad19df9f8a3d2fd4ea2bea0a077db99e4411535b26041e2192853ffcc1ab4`

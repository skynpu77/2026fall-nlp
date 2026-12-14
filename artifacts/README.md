# Archived runs

| Archive | Contents |
|---|---|
| `b6-6h-code.zip` | Original D/E code, frozen 320-item parent pool and first evaluation subsets, plus the smoke-test LoRA. |
| `b6-6h-results.tar.gz` | 768 frozen calibration responses, calibration coefficients, initial D/E hard MATH and supplementary easy MATH/SVAMP responses. |
| `b6-final-adapters.tar.gz` | LoRA weights and configs for seeds 41 and 73, both D and E, plus per-step and per-group training records. |
| `b6-hard256-results.tar.gz` | 8,192 scored samples on the 256 new prompts, decoding metadata, replay code and aggregate results. |
| `pilot/` | Earlier screening, prefix-budget, pilot training and benchmark results. The four-arm MATH-500, SVAMP and 16-item Pass@8 archives back the pilot comparisons. |

The base model is downloaded separately from Hugging Face. The provenance and use of the original snapshots are documented in the [GPU guide](../docs/gpu.md).

From this directory you can verify every archive with `sha256sum -c SHA256SUMS` on Linux or `shasum -a 256 -c SHA256SUMS` on macOS.

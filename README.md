# Where Do Length Penalties Go?

Difficulty gating in Dr. GRPO for math reasoning  
CUHK-Shenzhen NLP, Fall 2026 · Final Project B6 · How the loss is computed

Does allocating a fixed amount of length penalty by observed difficulty improve accuracy or reduce generation cost? We use the success rate of eight responses to scale the penalty on long correct solutions. At the same nominal coefficient, gating deducted 22.1% less reward on shared calibration responses. The main comparison uses a fixed control calibrated to deduct the same total reward as the gate on those samples.

## Main result

The two policies meet the prespecified practical-equivalence margins for Pass@1 and mean generated tokens on **256 held-out Level 4–5 questions**. The four adapters correspond to methods D and E at training seeds 41 and 73. Each adapter generated eight attempts per problem, for 8,192 saved responses.

| Metric | Gate D | Calibrated fixed E | D minus E | Paired 95% interval |
|---|---:|---:|---:|---:|
| Pass@1 | 61.57% | 62.16% | −0.59 pp | [−1.81, +0.68] pp |
| Mean generated tokens | 675.3 | 678.3 | −0.44% relative | [−1.60%, +0.69%] |
| Pass@8 | 82.03% | 83.01% | −0.98 pp | [−3.13, +0.78] pp |

The primary margins are ±2 percentage points for Pass@1 and ±5% for mean tokens. Pass@8 is secondary. The 256 problems are disjoint from the initial 64 and evaluate the same trained adapters. The pooled 320-question result includes both cohorts. The two training seeds limit what the intervals can say about variation across future training runs.

![Paired intervals for the initial 64 and held-out 256 questions](results/figures/intervals.png)

## Reproduce the main table on CPU

Clone the repo and set up a Python 3.12 or 3.13 environment. On Linux, the commented CPU installation command avoids pulling CUDA libraries. The archived replay imports PyTorch and Transformers and uses verifier scores saved at evaluation time. It runs without a base-model download.

```bash
git clone https://github.com/skynpu77/2026fall-nlp.git
cd 2026fall-nlp
python3 -m venv .venv
source .venv/bin/activate
# Linux CPU wheel
# python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-replay.txt
bash scripts/replay.sh
```

The script checks the SHA-256 of the four original archives, verifies checkpoint identities and complete problem coverage, and compares the three regenerated JSON files with their archived copies. Outputs go to `reproduced/`. To use another location, pass its path after `scripts/replay.sh`. You can inspect the [independent 256](results/b6-hard256-report/independent_256.json) and [pooled 320](results/b6-hard256-report/combined_320.json) results without running the script.

## Replay the mechanism analyses

These scripts use Python's standard library.

```bash
python3 analysis/audit_allocation.py artifacts
python3 analysis/coverage_audit.py artifacts
```

On identical calibration responses, both rules deducted 46.90 total reward units. The share directed to groups with eight correct answers rose from 60.5% under the fixed control to 77.7% under gating. Applying both rules to the same calibration and training rollouts gave 0 advantage-sign disagreements across 2,304 saved responses. In the independent cohort, the two methods agreed on eight-attempt success in 493 of 512 paired problem–seed cells. The coverage script also uses saved prefix grades to check how the decision to gate changes with the available token budget.

Compare the replay output with [allocation.json](analysis/allocation.json) and [coverage.txt](analysis/coverage.txt). The plotting script rebuilds the paper figures with Matplotlib 3.10.3.

```bash
python -m pip install matplotlib==3.10.3
python3 analysis/figures.py
```

## Train or generate again on GPU

The [GPU guide](docs/gpu.md) gives commands to reuse the original D/E adapters or retrain both arms from the frozen model and splits. The historical four-arm baseline uses [the pilot runner](code/pilot/reproduce.sh). Measure the GPU rerun with the same caps, draws and grading rule. The Python/CUDA environment and exact seeds are recorded in [configs](configs/).

| Arm | Recipe |
|---|---|
| A | Standard GRPO with length and reward standard deviation normalization |
| B | Dr. GRPO with a fixed loss denominator and mean-centered rewards |
| C | Dr. GRPO with fixed length penalty, λ = 0.2 |
| D | Dr. GRPO with length penalty λ = 0.2 scaled by the group success rate |
| E | Dr. GRPO with fixed length penalty, λ = 0.15581165965841248 |

The runs use `Qwen/Qwen2.5-Math-1.5B-Instruct` at revision `aafeb0fc6f22cbf0eaeed126eff8be45b0360a35`. The base-weight SHA-256 is `08faf1e950173bb44c11d26df28c55da7237dc55c77dbc1cbae4a5d7584540d9`. D and E start from the same base and use 48 training prompts, eight completions per prompt, and 96 optimizer steps. Both use LoRA rank 16, AdamW with learning rate 1e−5, clipping at 0.2, and a 2,048-token completion cap. The measured training costs for D and E were 1.01 and 1.08 single-GPU hours, with peak allocated memory of 12.91 and 13.35 GiB.

## Repository contents

| Location | Contents |
|---|---|
| [code/confirm](code/confirm/) | Training, calibration and grading. The custom reward is [`shaped`](code/confirm/code/core.py#L64). |
| [code/hard256](code/hard256/) | Independent split reconstruction, evaluation and paired bootstrap, using the original [`replication.py`](code/hard256/code/replication.py). |
| [code/pilot](code/pilot/) | Original GRPO and Dr. GRPO training, fixed and gated baselines, SVAMP, and screening scripts. This archive predates the D/E confirmation. |
| [splits](splits/) | Frozen training, calibration and evaluation inputs. [The parent manifest](code/confirm/inputs/sealed_48h/manifest.json) pins dataset revisions and split digests. |
| [results](results/) | Initial 64 plus easy MATH/SVAMP, independent 256, pooled 320, four-arm pilot, figures and training telemetry. |
| [artifacts](artifacts/) | Original code archive, raw scored generations, four LoRA adapters, historical pilots and [checksums](artifacts/SHA256SUMS). |
| [licenses](licenses/) | Dataset sources and upstream notices. |

The main findings apply to the released model, training scale and decoding budget. Experiments shipped here use up to eight attempts per checkpoint. The course brief describes the reproducibility requirements. [B6 course page](https://nlp-course-cuhksz.github.io/final-project.html?lang=en#B6)

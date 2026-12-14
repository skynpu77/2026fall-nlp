# Rerun the D/E experiment on one GPU

Use the four archived LoRA adapters to regenerate answers, or retrain all four adapters from the pinned base model. Both routes generate answers on the first 64 hard problems and the disjoint 256-problem set. The first evaluation also includes 32 easier MATH-500 problems and 64 SVAMP problems. The [CPU replay](../README.md) checks the published numbers using the original saved answers.

## Set up the run

Use a Linux CUDA environment with Python 3.12 and a CUDA-enabled PyTorch install. The original run used PyTorch 2.12.1+cu130, Transformers 4.51.3, TRL 0.18.2 and PEFT 0.15.2. See the [training environment](../configs/train-environment.txt) and [inference environment](../configs/inference-environment.txt) for the complete version lists. The training machine reported 47.37 GiB of visible memory. Its highest recorded CUDA reserved allocation was 24.2 GiB. Decoding uses batches of up to eight questions with eight draws per question for the hard sets. The original four training runs took 2.09 GPU hours, the first evaluation took 0.75 and the 256-problem evaluation took 2.66.

Run these commands from the repository root in the prepared environment. Set `B6_RUN_PARENT` to a persistent volume with space for the base checkpoint, training checkpoints and generated responses. It defaults to the directory containing the repository.

```bash
set -euo pipefail
export B6_REPO="$PWD"
export B6_WORK
B6_WORK="$(mktemp -d "${B6_RUN_PARENT:-$(dirname "$PWD")}/b6-gpu.XXXXXXXX")"
printf 'Run directory: %s\n' "$B6_WORK"
mkdir -p "$B6_WORK/first" "$B6_WORK/hard256"

# Unpack code, frozen splits and the calibration manifest. The run starts without predictions.
python3 -m zipfile -e "$B6_REPO/artifacts/b6-6h-code.zip" "$B6_WORK/first"
tar -xzf "$B6_REPO/artifacts/b6-6h-results.tar.gz" -C "$B6_WORK/first" run/train_data
tar -xzf "$B6_REPO/artifacts/b6-hard256-results.tar.gz" -C "$B6_WORK/hard256" code
python3 -m pip install -r "$B6_WORK/first/code/requirements.txt" numpy

# Download the pinned base model and tokenizer. Skip this command if a local
# snapshot is available, and set B6_LOCAL_MODEL to that snapshot instead.
export B6_LOCAL_MODEL="$B6_WORK/model"
python3 "$B6_REPO/code/pilot/b6-pilot/fetch_model.py" \
  --data "$B6_REPO/code/pilot/b6-pilot/data" --out "$B6_LOCAL_MODEL"
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2

(
  cd "$B6_WORK/first/code"
  python3 - <<'PY'
import os
from pathlib import Path

import torch
import transformers
from runtime import frozen
from spec import BASE_SHA, INPUT, OUT, sha

assert torch.cuda.is_available() and torch.cuda.device_count() == 1
assert transformers.__version__ == "4.51.3"
assert sha(Path(os.environ["B6_LOCAL_MODEL"]) / "model.safetensors") == BASE_SHA
manifest, train = frozen(OUT / "train_data", "train")
assert len(train) == 48 and 0.15581 < manifest["lambda_E"] < 0.15582
for name, count in (("hard", 64), ("easy", 32), ("svamp", 64)):
    assert len(frozen(OUT / "data", name)[1]) == count
assert len(frozen(INPUT / "sealed_48h", "hard")[1]) == 320
print(torch.__version__, torch.cuda.get_device_name(0))
print("Verified the weights, the frozen splits and the calibration coefficient.")
PY
)
```

The base model is Qwen/Qwen2.5-Math-1.5B-Instruct at revision `aafeb0fc6f22cbf0eaeed126eff8be45b0360a35`. The setup uses the original calibrated coefficient for E from `first/run/train_data/manifest.json`. D uses 0.2 with the difficulty gate.

## Choose the adapters

### A. Use the archived adapters

The four final adapters have seeds 41 and 73 for both D and E. `generate.py evaluate` verifies each adapter against the SHA-256 in its training summary before decoding.

```bash
tar -xzf "$B6_REPO/artifacts/b6-final-adapters.tar.gz" \
  -C "$B6_WORK/first" run/training
```

### B. Retrain both methods with the original seeds

Start with a fresh setup and select this route before extracting archived adapters. Each job trains a LoRA on the same 48 prompts for 96 optimizer steps. Run the telemetry and checkpoint-resume smoke check before the four training jobs.

```bash
cd "$B6_WORK/first"
mv run/training_check.json run/training_check.archived.json
python3 code/train_confirm.py --seed 41 --arm D --smoke reference --no-metrics
python3 code/train_confirm.py --seed 41 --arm D --smoke uninterrupted
python3 code/train_confirm.py --seed 41 --arm D --smoke resumed --pause 2
python3 code/train_confirm.py --seed 41 --arm D --smoke resumed
python3 code/train_confirm.py --check

python3 -u code/train_confirm.py --seed 41 --arm D
python3 -u code/train_confirm.py --seed 41 --arm E
python3 -u code/train_confirm.py --seed 73 --arm E
python3 -u code/train_confirm.py --seed 73 --arm D
python3 code/analyze.py training
```

The last command checks paired question order, 48 rollout groups and 96 updates for each job, and checkpoint and adapter hashes. It records the results in `first/run/training_coverage.json`. Rerun an interrupted formal training command in the same directory with the same settings to resume from a verified checkpoint.

## Generate new answers and build the reports

Use the same copy of all four adapters across both evaluations. `check-hf` tests adapter loading and seeded replay with the Transformers backend. The two evaluation runs each write their own `run/evaluation/` directory. If decoding is interrupted, rerun `generate.py evaluate` in the same directory to reuse validated shards.

```bash
cd "$B6_WORK/first"
python3 code/generate.py check-hf
python3 -u code/generate.py evaluate

cd "$B6_WORK/hard256"
python3 code/replication.py prepare "$B6_WORK/first"
ln -s "$B6_WORK/first/run/training" run/training
cp "$B6_WORK/first/run/engine_check.json" run/engine_check.json
python3 -u code/generate.py evaluate
python3 code/replication.py report "$B6_WORK/first"

# Also summarize the first 64 hard problems on their own.
PYTHONPATH="$PWD/code" python3 - <<'PY'
import os
from pathlib import Path

from analyze import read_evaluation
from core import dump
from replication import summary
from runtime import frozen
from spec import jobs

work = Path(os.environ["B6_WORK"])
first_run = work / "first" / "run"
_, rows = frozen(first_run / "data", "hard")
assert len(rows) == 64
metrics = {(seed, arm): read_evaluation("hard", rows, seed, arm, first_run)[0]
           for seed, arm in jobs()}
dump(work / "hard256" / "run" / "report" / "initial_64.json", summary(metrics, rows))
PY
```

| Output in `hard256/run/report/` | Meaning |
| --- | --- |
| `initial_64.json` | First hard set with 2,048 completions across four adapters |
| `independent_256.json` | Primary hard set with 8,192 completions across the same four adapters |
| `combined_320.json` | Pooled results over the two disjoint sets |
| `coverage.json` | Sample counts, fresh decoding time and checksums of the two larger summaries |

Compare the regenerated accuracy, length and paired intervals against the [archived results](../results/b6-hard256-report/). New training and sampling can change the estimates across hardware and software builds. The CPU replay is the exact check of the published reports.

For the earlier A/B/C/D experiments, see the [pilot reproduction script](../code/pilot/reproduce.sh) and [pilot result tables](../results/pilot/).

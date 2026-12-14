"""Compare reward contrasts across the original and harder pilot datasets."""
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

from core import GROUP, centered, digest, dump, read_jsonl, shaped

def read_run(name):
    base = Path("runs") / name
    rows = [json.loads(f.read_text()) for f in sorted((base / "groups").glob("*.json"))]
    if len(rows) != 64 or len({row["qid"] for row in rows}) != 64:
        raise ValueError(f"Expected 64 distinct prompt groups at {base}")
    return rows

def stats(rows):
    correct_counts = Counter()
    tokens = truncations = failed = differing = relevant = gated_active = 0
    magnitudes = []
    qids = []
    for row in rows:
        s = row["samples"]
        assert len(s) == GROUP
        correct = [p["correct"] for p in s]
        lengths = [p["tokens"] for p in s]
        k = sum(correct)
        correct_counts[k] += 1
        tokens += sum(lengths)
        truncations += sum(p["truncated"] for p in s)
        failed += sum(p["status"] != "parsed" for p in s)
        baseline, fixed, gated = (centered(shaped(correct, lengths, method)) for method in ("dr", "fixed", "gated"))
        delta = mean(abs(f-g) for f,g in zip(fixed,gated))
        magnitudes.append(delta)
        if delta > 1e-9:
            differing += 1
            if 2 <= k <= 4:
                relevant += 1
                qids.append(row["qid"])
        gated_active += any(abs(b-g) > 1e-9 for b,g in zip(baseline,gated))
    n = len(rows)
    return dict(questions=n, responses=n*GROUP, correct=sum(k*v for k,v in correct_counts.items()),
        pass_rate=sum(k*v for k,v in correct_counts.items())/(n*GROUP), mean_tokens=tokens/(n*GROUP),
        truncated=truncations, extract_failed=failed, differing=differing, middle_signal=relevant,
        middle_qids=qids, gated_active=gated_active, all_correct=correct_counts[8],
        all_wrong=correct_counts[0], correct_count_histogram={i:correct_counts[i] for i in range(GROUP+1)},
        mean_advantage_delta=mean(magnitudes),
        seconds=sum(r["generation_seconds"] for r in rows))

base, harder = read_run("base"), read_run("level34")
manifest = json.loads(Path("data-level34/manifest.json").read_text())
assert digest(read_jsonl("data-level34/pilot.jsonl")) == manifest["hashes"]["pilot"]
assert {r["qid"] for r in base}.isdisjoint({r["qid"] for r in harder})
conf_base, conf_hard = [json.loads(Path(f"runs/{name}/config.json").read_text()) for name in ("base","level34")]
for k in ("model","revision","seed","cap","group","temperature","top_p"):
    assert conf_base[k] == conf_hard[k], (k, conf_base[k], conf_hard[k])
assert Counter(row["level"] for row in harder) == {3:32,4:32}
summary = {
    "original_mixed": stats(base),
    "original_math_only": stats([r for r in base if r["source"] == "math"]),
    "followup_level34": stats(harder),
    "level3": stats([r for r in harder if r["level"] == 3]),
    "level4": stats([r for r in harder if r["level"] == 4]),
}
dump("runs/level34/comparison.json", summary)
print(json.dumps({k:{m:v[m] for m in ("questions","pass_rate","all_correct","all_wrong","differing","middle_signal","mean_advantage_delta","mean_tokens","seconds","truncated","extract_failed")}
                  for k,v in summary.items()},indent=2))
files = [Path(f) for f in ("prepare_harder.py","compare_pilots.py","level34-prepare.log","level34-sample.log","level34-diagnose.log","level34.exit")]
files += list(Path("data-level34").glob("*"))
files += [Path("data/licenses/MATH.txt")]
files += [f for f in Path("runs/level34").rglob("*") if f.is_file()]
with ZipFile("../b6-level34-results.zip", "w", compression=ZIP_DEFLATED) as archive:
    for file in files:
        archive.write(file, file)

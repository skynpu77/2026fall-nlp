"""Freeze a follow-up pilot: 32 MATH train problems at each of Levels 3 and 4."""
import hashlib
import io
import json
import random
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import requests
from huggingface_hub import HfApi
from transformers import AutoTokenizer

from core import PROMPT_CAP, digest, dump, last_box, read_jsonl, write_jsonl
from grading import parsed
from prepare import MATH
from runtime import rendered

original = Path("data")
out = Path("data-level34")
manifest = json.loads((original / "manifest.json").read_text())
if (out / "manifest.json").exists():
    rows = read_jsonl(out / "pilot.jsonl")
    actual = json.loads((out / "manifest.json").read_text())
    assert digest(rows) == actual["hashes"]["pilot"]
    assert Counter(r["level"] for r in rows) == {3: 32, 4: 32}
    print("Reusing the frozen 64-question follow-up.", flush=True)
    raise SystemExit

api = HfApi()
revision = manifest["data_revisions"][MATH]
info = api.dataset_info(MATH, revision=revision, files_metadata=True)
assert info.sha == revision
def read(split):
    file = f"data/{split}-00000-of-00001.parquet"
    entry = next(f for f in info.siblings if f.rfilename == file)
    url = f"{api.endpoint}/datasets/{MATH}/resolve/{revision}/{file}"
    r = requests.get(url, timeout=(20,90))
    r.raise_for_status()
    if len(r.content) != entry.size or hashlib.sha256(r.content).hexdigest() != entry.lfs.sha256:
        raise ValueError(f"Checksum or size mismatch for {split}")
    return pq.read_table(io.BytesIO(r.content)).to_pylist()

def normalize(q):
    return " ".join(q.split()).casefold()

seen = set()
for split in ("train", "dev"):
    rows = read_jsonl(original / f"{split}.jsonl")
    assert digest(rows) == manifest["hashes"][split]
    seen.update(normalize(row["question"]) for row in rows)
seen.update(normalize(row["problem"]) for row in read("test"))
tok = AutoTokenizer.from_pretrained("model", local_files_only=True)
buckets = {3: [], 4: []}
skipped = Counter()
for i, raw in enumerate(read("train")):
    match = re.fullmatch(r"Level\s*([34])", str(raw["level"]).strip(), flags=re.I)
    if not match:
        continue
    level = int(match[1])
    question = raw["problem"].strip()
    key = normalize(question)
    if not key or key in seen:
        skipped[f"level{level}_duplicate_or_excluded"] += 1
        continue
    gold = last_box(raw["solution"])
    if not gold:
        skipped[f"level{level}_missing_box"] += 1
        continue
    seen.add(key)
    buckets[level].append(dict(qid=f"math-train-{i}", question=question, gold=gold, level=level, source="math"))
seed = 2027
rng = random.Random(seed)
for level, bucket in buckets.items():
    rng.shuffle(bucket)
    accepted = []
    for row in bucket:
        if not parsed(row["gold"]):
            skipped[f"level{level}_unparseable_gold"] += 1
            continue
        try:
            rendered(tok, row)
        except ValueError:
            skipped[f"level{level}_over_{PROMPT_CAP}_prompt_tokens"] += 1
            continue
        accepted.append(row)
        if len(accepted) == 32:
            break
    if len(accepted) != 32:
        raise ValueError(f"Only {len(accepted)} eligible level {level} problems")
    buckets[level] = accepted

rows = [row for pair in zip(buckets[3], buckets[4]) for row in pair]
out.mkdir(exist_ok=True)
write_jsonl(out / "pilot.jsonl", rows)
dump(out / "manifest.json", dict(model=manifest["model"], revision=manifest["revision"],
    seed=seed, data_revisions={MATH: revision}, counts={"3": 32, "4": 32},
    exclusions=["original frozen train and dev", "exact normalized question matches in MATH test"],
    skipped=skipped, hashes={"pilot": digest(rows)}))
print("Frozen 32 Level 3 and 32 Level 4 problems into", out, flush=True)

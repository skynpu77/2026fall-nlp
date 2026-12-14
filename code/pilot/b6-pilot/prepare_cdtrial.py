"""Freeze the two-arm comparison's train and development partitions."""
import json
import random
from collections import Counter
from pathlib import Path

from core import digest, dump, write_jsonl

ROOT = Path("runs/screen45-aligned2048")
DATA = Path("data-cdtrial")
SEED = 3041
manifest = json.loads(Path("data/manifest.json").read_text())
trainable = json.loads((ROOT/"validation_plan.json").read_text())
candidates = [row for file in sorted((ROOT/"screen").glob("batch-*.json"))
              for row in json.loads(file.read_text())["groups"]]
assert len(candidates)==96
body_keys = ("qid","source","level","question","gold")
rows = {r["qid"]:{**{key:r[key] for key in body_keys},
    "start_correct":sum(s["correct"] for s in r["samples"])} for r in candidates}
assert len(rows)==96
rng = random.Random(SEED)
keep = [rows[r["qid"]] for r in trainable if r["cohort"]=="selected"]
assert len(keep)==16 and all(1<=r["start_correct"]<=2 for r in keep)
train_a, held_a = [], []
for level,n in ((4,4),(5,8)):
    items = [r for r in keep if r["level"]==level]
    rng.shuffle(items)
    train_a += items[:n]
    held_a += items[n:]
easy = [r for r in rows.values() if r["start_correct"]==4]
train_b, held_b = [], []
for level in (4,5):
    items = [r for r in easy if r["level"]==level]
    rng.shuffle(items)
    train_b += items[:6]
    held_b += items[6:14]
high = [r for r in rows.values() if r["start_correct"]==3]
low = [r for r in rows.values() if r["start_correct"]==0]
rng.shuffle(high)
rng.shuffle(low)
train = train_a+train_b
dev = [{**r,"bucket":"easy"} for r in held_b] + [
    {**r,"bucket":"harder"} for r in held_a+high[:6]+low[:6]]
rng.shuffle(train)
rng.shuffle(dev)
assert len(train)==24 and len(dev)==32 and len({r["qid"] for r in train+dev})==56
assert Counter(r["bucket"] for r in dev) == {"easy":16,"harder":16}
assert {r["question"] for r in train}.isdisjoint(r["question"] for r in dev)
DATA.mkdir(exist_ok=True)
new = dict(seed=SEED, model=manifest["model"],revision=manifest["revision"],
    data_revisions=manifest["data_revisions"], source="96 frozen MATH Level 4/5 training-prefix candidates",
    train_mix="12 independently shortlisted + 12 initial 4/4",
    dev_mix="16 initial 4/4 + 4 initial 1–2/4 + 6 initial 3/4 + 6 initial 0/4",
    hashes={"pilot":digest(train),"dev":digest(dev)})
if (DATA/"manifest.json").exists():
    assert json.loads((DATA/"manifest.json").read_text())==new
write_jsonl(DATA/"pilot.jsonl",train)
write_jsonl(DATA/"dev.jsonl",dev)
dump(DATA/"manifest.json",new)
print("Frozen 24 training and 32 disjoint dev prompts.")

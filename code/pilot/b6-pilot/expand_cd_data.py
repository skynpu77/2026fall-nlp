"""Expand the frozen data to 48 prompts while preserving the medium/easy mix."""
import json
import random
import re
from collections import Counter
from pathlib import Path

from huggingface_hub import HfApi
from transformers import AutoTokenizer

import screening_pilot as pilot
from core import digest, dump, last_box, read_jsonl, write_jsonl
from grading import parsed
from prepare import MATH
from runtime import frozen, load_policy, model_override, rendered

ROOT = Path("runs/cdtrial-expanded48")
DATA = Path("data-cdtrial-expanded48")
ALIGNED = Path("runs/screen45/candidates.json")
DATA_SEED = 5862
SCREEN = dict(seed=7849,draws=4,batch=8)
SCREEN_BACKUP = dict(seed=7850,draws=4,batch=8)


def new_pool(manifest, full_rows):
    api=HfApi()
    rev=manifest["data_revisions"][MATH]
    snapshot=api.dataset_info(MATH,revision=rev,files_metadata=True)
    assert snapshot.sha==rev
    exclude={pilot.normalize(r["problem"]) for r in pilot.read_snapshot(api,snapshot,"test")}
    prior = read_jsonl("data/train.jsonl")+read_jsonl("data/dev.jsonl")+read_jsonl("data-level34/pilot.jsonl")
    prior += json.loads(ALIGNED.read_text()) + full_rows
    exclude.update(pilot.normalize(r["question"]) for r in prior)
    tok=AutoTokenizer.from_pretrained(model_override() or "model",local_files_only=True)
    buckets={4:[],5:[]}
    for i,row in enumerate(pilot.read_snapshot(api,snapshot,"train")):
        level=re.fullmatch(r"(?:Level\s*)?([45])",str(row["level"]).strip(),flags=re.I)
        if not level:
            continue
        level=int(level[1])
        q=row["problem"].strip()
        key=pilot.normalize(q)
        gold=last_box(row["solution"])
        if key in exclude or not key or not gold or pilot.FIGURE.search(q):
            continue
        exclude.add(key)
        buckets[level].append(dict(qid=f"math-train-{i}",source="math",level=level,question=q,gold=gold))
    rng=random.Random(DATA_SEED)
    filtered={}
    for level,rows in buckets.items():
        rng.shuffle(rows)
        bucket=[]
        for row in rows:
            if not parsed(row["gold"]):
                continue
            try:
                rendered(tok,row)
            except ValueError:
                continue
            bucket.append(row)
            if len(bucket)==96:
                break
        assert len(bucket)==96
        filtered[level]=bucket
    return [r for pair in zip(filtered[4],filtered[5]) for r in pair]


def choose(rows, min_easy=12):
    middle=[r for r in rows if 1<=pilot.count_correct(r)<=2]
    easy=[r for r in rows if pilot.count_correct(r)==4]
    if len(middle)<12 or len(easy)<min_easy:
        return None
    rng=random.Random(DATA_SEED + 1)
    rng.shuffle(middle)
    rng.shuffle(easy)
    # Prefer an even level mix for the new easy prompts. The medium pool is sampled as frozen.
    easy=[r for level in (4,5) for r in [x for x in easy if x["level"]==level][:6]]
    if len(easy)!=12:
        return None
    chosen=middle[:12]+easy
    return [{**{k:v for k,v in r.items() if k!="samples"},
             "start_correct":pilot.count_correct(r)} for r in chosen]


def main():
    if (DATA/"manifest.json").is_file():
        m,rows=frozen(DATA,"pilot")
        assert len(rows)==48
        print("Reusing existing frozen 48 prompts.",flush=True)
        return
    m,old=frozen("data-cdtrial","pilot")
    _,previous_dev=frozen("data-cdtrial","dev")
    _,bench=frozen("runs/cdtrial-replication/benchmark","dev")
    ROOT.mkdir(parents=True,exist_ok=True)
    path=ROOT/"screen_pool.json"
    if path.exists():
        pool=json.loads(path.read_text())
    else:
        pool=new_pool(m,old+previous_dev+bench)
        dump(path,pool)
    assert Counter(r["level"] for r in pool)=={4:96,5:96}
    tok,model=load_policy(m,model_override())
    model.to("cuda").eval()
    pilot.OUT,pilot.COMPLETION_CAP=ROOT,2048
    pilot.verified_json(ROOT/"screen_design.json",dict(model=m["model"],revision=m["revision"],
        dataset_revision=m["data_revisions"][MATH],pool_hash=digest(pool),initial_candidates=128,
        extra_candidates_only_if_needed=64,cap=2048,screen=SCREEN,backup_screen=SCREEN_BACKUP))
    screened=pilot.stage("screen128",pool[:128],SCREEN,tok,model)
    newly_selected=choose(screened)
    if newly_selected is None:
        screened+=pilot.stage("screen_backup64",pool[128:],SCREEN_BACKUP,tok,model)
        newly_selected=choose(screened)
    if newly_selected is None:
        raise RuntimeError("Need more eligible mid-pass or easy questions")
    train=old+newly_selected
    random.Random(DATA_SEED+2).shuffle(train)
    ids={r["qid"] for r in train}
    assert len(ids)==48 and len(train)==48
    assert ids.isdisjoint(r["qid"] for r in previous_dev+bench)
    assert sum(1<=r["start_correct"]<=2 for r in train)==24
    assert sum(r["start_correct"]==4 for r in train)==24
    DATA.mkdir(exist_ok=True)
    write_jsonl(DATA/"pilot.jsonl",train)
    dump(DATA/"manifest.json",dict(model=m["model"],revision=m["revision"],data_revisions=m["data_revisions"],
        initial_hash=m["hashes"]["pilot"],hashes={"pilot":digest(train)},screened=len(screened),
        selected_new=24,older_rows=24,total_groups=48,medium=24,easy=24))
    print(f"Frozen {len(train)} prompts after screening {len(screened)} new candidates.",flush=True)


if __name__=="__main__":
    main()

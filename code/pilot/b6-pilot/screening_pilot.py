"""Validate pass-rate enrichment on independent samples from a frozen model."""
import hashlib
import io
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

import pyarrow.parquet as pq
import requests
import torch
from huggingface_hub import HfApi
from transformers import GenerationConfig, set_seed

from core import COMPLETION_CAP, TEMPERATURE, TOP_P, digest, dump, last_box, read_jsonl, shaped, centered
from grading import grade, parsed
from prepare import MATH
from runtime import device_info, load_policy, model_override, rendered
from sample import trimmed

OUT = Path("runs/screen45")
SCREEN = dict(seed=1731, draws=4, batch=4)
RECHECK = dict(seed=6427, draws=8, batch=2)
DATA_SEED = 2028
SELECTION_SEED = 2229
CANDIDATES_PER_LEVEL = 48
MAX_SELECTED_PER_LEVEL = 16
FIGURE = re.compile(r"\[\s*(?:asy|tikz)\s*\]|\\includegraphics|"
                    r"(?:figure|diagram|graph)\s+(?:shown|below|above|to the right|to the left)|"
                    r"as shown(?:\s|[.,;:])", re.I)


def verified_json(path, value):
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError(f"Inputs changed since {path} was frozen")
    dump(path, value)


def read_snapshot(api, info, split):
    file = f"data/{split}-00000-of-00001.parquet"
    entry = next(f for f in info.siblings if f.rfilename == file)
    url = f"{api.endpoint}/datasets/{MATH}/resolve/{info.sha}/{file}"
    r = requests.get(url, timeout=(20,90))
    r.raise_for_status()
    if len(r.content) != entry.size or hashlib.sha256(r.content).hexdigest() != entry.lfs.sha256:
        raise ValueError(f"Checksum or size mismatch for {split}")
    return pq.read_table(io.BytesIO(r.content)).to_pylist()


def normalize(q):
    return " ".join(q.split()).casefold()


def candidates(manifest, tok):
    path = OUT/"candidates.json"
    if path.exists():
        rows = json.loads(path.read_text())
        assert digest(rows) == json.loads((OUT/"dataset.json").read_text())["candidate_hash"]
        return rows
    api = HfApi()
    rev = manifest["data_revisions"][MATH]
    info = api.dataset_info(MATH, revision=rev, files_metadata=True)
    assert info.sha == rev
    avoid = {normalize(r["problem"]) for r in read_snapshot(api,info,"test")}
    for old in ("data/train.jsonl","data/dev.jsonl","data-level34/pilot.jsonl"):
        avoid.update(normalize(r["question"]) for r in read_jsonl(old))
    buckets = {4:[],5:[]}
    for i, raw in enumerate(read_snapshot(api,info,"train")):
        match = re.fullmatch(r"(?:Level\s*)?([45])",str(raw["level"]).strip(),flags=re.I)
        if not match:
            continue
        level = int(match[1])
        q = raw["problem"].strip()
        gold = last_box(raw["solution"])
        key = normalize(q)
        if not key or key in avoid or not gold or FIGURE.search(q):
            continue
        avoid.add(key)
        buckets[level].append(dict(qid=f"math-train-{i}",source="math",level=level,question=q,gold=gold))
    rng = random.Random(DATA_SEED)
    for level, items in buckets.items():
        rng.shuffle(items)
        selected = []
        for row in items:
            if not parsed(row["gold"]):
                continue
            try:
                rendered(tok,row)
            except ValueError:
                continue
            selected.append(row)
            if len(selected) == CANDIDATES_PER_LEVEL:
                break
        if len(selected) != CANDIDATES_PER_LEVEL:
            raise ValueError(f"Insufficient eligible Level {level} problems")
        buckets[level] = selected
    rows = [r for pair in zip(buckets[4],buckets[5]) for r in pair]
    dump(OUT/"dataset.json",dict(data_seed=DATA_SEED,revision=rev,candidate_hash=digest(rows),
        excluded=["exact test questions","earlier frozen splits and pilots","diagram markup or references"],
        per_level=CANDIDATES_PER_LEVEL))
    dump(path,rows)
    print(f"Frozen {len(rows)} candidates at revision {rev}",flush=True)
    return rows


def generate_batch(tok, model, batch, params):
    inp = tok([rendered(tok,r) for r in batch],padding=True,return_tensors="pt",
              add_special_tokens=False,return_token_type_ids=False).to("cuda")
    draws = params["draws"]
    generation = GenerationConfig(do_sample=True,temperature=TEMPERATURE,top_p=TOP_P,top_k=0,
        max_new_tokens=COMPLETION_CAP,num_return_sequences=draws,use_cache=True,
        pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id,bos_token_id=tok.bos_token_id)
    qids = [r["qid"] for r in batch]
    set_seed(int(digest([params["seed"],qids])[:8],16))
    start = time.perf_counter()
    with torch.inference_mode():
        ids = model.generate(**inp,generation_config=generation)[:,inp.input_ids.shape[1]:].cpu().tolist()
    elapsed = time.perf_counter()-start
    assert len(ids)==len(batch)*draws
    groups = []
    for i,row in enumerate(batch):
        samples = []
        for seq in ids[i*draws:(i+1)*draws]:
            seq,ended = trimmed(seq,tok.eos_token_id)
            text = tok.decode(seq,skip_special_tokens=True)
            correct,answer,status = grade(text,row["gold"])
            samples.append(dict(text=text,correct=correct,answer=answer,status=status,tokens=len(seq),truncated=not ended))
        groups.append(dict(**row,samples=samples))
    return dict(seconds=elapsed,qids=qids,groups=groups)


def count_correct(row):
    return sum(s["correct"] for s in row["samples"])


def stage(name,rows,params,tok,model):
    out = OUT/name
    out.mkdir(exist_ok=True)
    verified_json(out/"config.json",dict(**params,ordered_rows_hash=digest(rows)))
    result = []
    for i in range(0,len(rows),params["batch"]):
        batch = rows[i:i+params["batch"]]
        path = out/f"batch-{i//params['batch']:03}.json"
        if path.exists():
            complete = json.loads(path.read_text())
            assert complete["qids"]==[r["qid"] for r in batch]
        else:
            complete = generate_batch(tok,model,batch,params)
            dump(path,complete)
        result.extend(complete["groups"])
        hist = dict(sorted(Counter(map(count_correct,result)).items()))
        print(f"{name} {len(result)}/{len(rows)} histogram={hist}",flush=True)
    return result


def select_recheck(rows):
    rng = random.Random(SELECTION_SEED)
    plan, screen = [], {}
    for level in (4,5):
        group = [r for r in rows if r["level"]==level]
        hist = Counter(map(count_correct,group))
        target = [r for r in group if 1<=count_correct(r)<=2]
        rest = [r for r in group if not 1<=count_correct(r)<=2]
        rng.shuffle(target)
        rng.shuffle(rest)
        n = min(len(target),len(rest),MAX_SELECTED_PER_LEVEL)
        screen[level] = dict(histogram={k:hist[k] for k in range(5)},eligible=len(target),matched=n)
        for cohort, members in (("selected",target[:n]),("control",rest[:n])):
            plan.extend(dict(**{k:v for k,v in r.items() if k!="samples"},cohort=cohort,
                             screening_correct=count_correct(r)) for r in members)
    rng.shuffle(plan)
    verified_json(OUT/"validation_plan.json",plan)
    dump(OUT/"screen_counts.json",screen)
    print(f"Frozen recheck plan: {screen}",flush=True)
    return plan


def wilson(k,n):
    p = k/n
    z = 1.959964
    d = 1+z*z/n
    mid = (p+z*z/(2*n))/d
    margin = z*math.sqrt((p*(1-p)+z*z/(4*n))/n)/d
    return [max(0.0,mid-margin),min(1.0,mid+margin)]


def statistics(rows):
    n = len(rows)
    if not n:
        return dict(questions=0)
    hist, deltas, middle = Counter(), [], 0
    samples = [s for r in rows for s in r["samples"]]
    for row in rows:
        labels = [s["correct"] for s in row["samples"]]
        lengths = [s["tokens"] for s in row["samples"]]
        k = sum(labels)
        hist[k] += 1
        a,b = [centered(shaped(labels,lengths,arm)) for arm in ("fixed","gated")]
        delta = mean(abs(x-y) for x,y in zip(a,b))
        deltas.append(delta)
        middle += 2<=k<=4 and delta>1e-9
    return dict(questions=n,middle_signal=middle,middle_fraction=middle/n,middle_wilson95=wilson(middle,n),
        different_adv=sum(d>1e-9 for d in deltas),accuracy=mean(s["correct"] for s in samples),
        mean_tokens=mean(s["tokens"] for s in samples),truncated=sum(s["truncated"] for s in samples),
        parse_failure=sum(s["status"]!="parsed" for s in samples),mean_advantage_delta=mean(deltas),
        histogram={k:hist[k] for k in range(9)})


def write_report(rows):
    report,pairs = {},[]
    for name in ("selected","control"):
        group = [r for r in rows if r["cohort"]==name]
        report[name] = dict(total=statistics(group),
            by_level={n:statistics([r for r in group if r["level"]==n]) for n in (4,5)})
    for r in rows:
        good = sorted((s for s in r["samples"] if s["correct"]),key=lambda s:s["tokens"])
        if 2<=len(good)<=4 and good[0]["tokens"]<good[-1]["tokens"]:
            pairs.append({**{k:v for k,v in r.items() if k!="samples"},"shorter":good[0],"longer":good[-1]})
    dump(OUT/"validation_pairs.json",pairs)
    dump(OUT/"comparison.json",report)
    print(json.dumps(report,indent=2),flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    m = json.loads(Path("data/manifest.json").read_text())
    verified_json(OUT/"config.json",dict(model=m["model"],revision=m["revision"],hardware=device_info(),
        max_tokens=COMPLETION_CAP,temperature=TEMPERATURE,top_p=TOP_P,top_k=0,selection_seed=SELECTION_SEED,
        screen_rule="1–2 of 4 correct",check_rule="2–4 of 8 correct with unequal correct lengths",
        cap_per_level_and_cohort=MAX_SELECTED_PER_LEVEL))
    tok,model = load_policy(m,model_override())
    model.to("cuda").eval()
    first = stage("screen",candidates(m,tok),SCREEN,tok,model)
    plan = select_recheck(first)
    final = stage("validation",plan,RECHECK,tok,model)
    write_report(final)
    with ZipFile("../b6-screening-results.zip","w",compression=ZIP_DEFLATED) as archive:
        for f in sorted(OUT.rglob("*")):
            if f.is_file():
                archive.write(f,f)
        archive.write("screening_pilot.py")
        archive.write("data/licenses/MATH.txt")


if __name__=="__main__":
    main()

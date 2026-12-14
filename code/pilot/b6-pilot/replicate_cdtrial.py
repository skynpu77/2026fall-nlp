"""Evaluate the two independently trained pairs on untouched MATH problems."""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
import random
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

import requests
from huggingface_hub import HfApi
from transformers import AutoTokenizer

import evaluate_cdtrial as original
from core import digest, dump, last_box, write_jsonl, read_jsonl
from grading import parsed
from runtime import device_info, frozen, model_override, rendered
from screening_pilot import FIGURE, MATH, normalize, read_snapshot

ROOT = Path("runs/cdtrial-replication")
DATA = ROOT / "benchmark"
SEEDS = {41:Path("runs/cdtrial"),73:Path("runs/cdtrial-seed73")}
MATH500 = "HuggingFaceH4/MATH-500"
MATH500_REV = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
DATA_SEED = 3916
EVAL_SEED = 25741
DRAWS = 2
BATCH = 16
LEVEL_COUNTS = {1:16,2:16,3:16,4:24,5:24}


def reserve_math500(api):
    info = api.dataset_info(MATH500, revision=MATH500_REV, files_metadata=True)
    assert info.sha==MATH500_REV
    name="test.jsonl"
    entry = next(f for f in info.siblings if f.rfilename==name)
    response=requests.get(f"{api.endpoint}/datasets/{MATH500}/resolve/{info.sha}/{name}",timeout=(15,45))
    response.raise_for_status()
    payload = response.content
    if entry.lfs:
        checksum = hashlib.sha256(payload).hexdigest()
        assert checksum == entry.lfs.sha256
    else:
        checksum = hashlib.sha1(f"blob {len(payload)}\0".encode()+payload).hexdigest()
        assert checksum == entry.blob_id
    rows = [json.loads(line) for line in payload.splitlines() if line.strip()]
    assert len(rows)==500
    return {normalize(row["problem"]) for row in rows}


def prepare():
    if (DATA/"manifest.json").is_file():
        return frozen(DATA,"dev")
    m,train = frozen("data-cdtrial","pilot")
    _,pilot_dev = frozen("data-cdtrial","dev")
    api=HfApi()
    info=api.dataset_info(MATH,revision=m["data_revisions"][MATH],files_metadata=True)
    assert info.sha==m["data_revisions"][MATH]
    public_test = read_snapshot(api,info,"test")
    reserved = reserve_math500(api)
    earlier = train + pilot_dev + read_jsonl("data/train.jsonl") + read_jsonl("data/dev.jsonl") + read_jsonl("data-level34/pilot.jsonl")
    earlier.extend(json.loads(Path("runs/screen45/candidates.json").read_text()))
    excluded = reserved | {normalize(r["question"]) for r in earlier}
    tok=AutoTokenizer.from_pretrained(model_override() or "model",local_files_only=True)
    tok.padding_side="left"
    buckets = {k:[] for k in LEVEL_COUNTS}
    seen = set(excluded)
    for idx,row in enumerate(public_test):
        level = re.fullmatch(r"(?:Level\s*)?([1-5])",str(row["level"]).strip(),flags=re.I)
        if not level:
            continue
        level=int(level[1])
        question=row["problem"].strip()
        key=normalize(question)
        answer=last_box(row["solution"])
        if key in seen or not key or not answer or FIGURE.search(question):
            continue
        seen.add(key)
        buckets[level].append(dict(qid=f"math-test-{idx}",source="math",question=question,
            gold=answer,level=level,bucket="easy" if level<=3 else "harder"))
    rng=random.Random(DATA_SEED)
    dev=[]
    for level, count in LEVEL_COUNTS.items():
        pool=buckets[level]
        rng.shuffle(pool)
        selected=[]
        for row in pool:
            if not parsed(row["gold"]):
                continue
            try:
                rendered(tok,row)
            except ValueError:
                continue
            selected.append(row)
            if len(selected)==count:
                break
        assert len(selected)==count
        dev.extend(selected)
    rng.shuffle(dev)
    assert len(dev)==96 and len({row["qid"] for row in dev})==96
    assert not any(normalize(row["question"]) in excluded for row in dev)
    DATA.mkdir(parents=True,exist_ok=True)
    write_jsonl(DATA/"dev.jsonl",dev)
    dump(DATA/"manifest.json",dict(seed=DATA_SEED,model=m["model"],revision=m["revision"],
        data_revisions={MATH:info.sha, MATH500:MATH500_REV},level_counts=LEVEL_COUNTS,
        exclusions="MATH-500, earlier training/dev/pilot prompts by normalized exact text, figures, unparseable gold and overlong prompts",
        hashes={"dev":digest(dev)}))
    return frozen(DATA,"dev")


def summarize(groups, cap, per_adapter):
    result=original.stats(groups,cap)
    if per_adapter:
        result["pass2"]=result.pop("pass4")
    else:
        result.pop("pass4")
    return result


def combine(evals,arm):
    pairs = zip(*(evals[str(seed)][arm] for seed in SEEDS),strict=True)
    merged=[]
    for pair in pairs:
        assert len({r["qid"] for r in pair})==1
        merged.append({**pair[0],"samples":[s for row in pair for s in row["samples"]]})
    return merged


def per_caps(groups, per_adapter):
    report={}
    for cap in original.CAPS:
        report[cap]={}
        for bucket in ("all","easy","harder"):
            batch={arm:[r for r in groups[arm] if bucket=="all" or r["bucket"]==bucket]
                   for arm in original.ARMS}
            report[cap][bucket]={**{arm:summarize(batch[arm],cap,per_adapter) for arm in original.ARMS},
                                "gated_minus_fixed":original.paired(batch["fixed"],batch["gated"],cap)}
    return report


def configure(seed, arm, source):
    work=ROOT/f"seed{seed}"
    arm_dir=work/arm
    arm_dir.mkdir(parents=True,exist_ok=True)
    adapter_path=(source/arm/"adapter").resolve()
    checkpointsInfo=adapter_path/"adapter_model.safetensors"
    assert checkpointsInfo.is_file()
    checksum=hashlib.file_digest(checkpointsInfo.open("rb"),"sha256").hexdigest()
    link=arm_dir/"adapter"
    if not link.is_symlink():
        link.symlink_to(adapter_path,target_is_directory=True)
    assert link.resolve()==adapter_path
    metadata=arm_dir/"adapter-checksum.json"
    payload=dict(file="adapter_model.safetensors",sha256=checksum,training_seed=seed)
    if metadata.exists():
        assert json.loads(metadata.read_text())==payload
    else:
        dump(metadata,payload)
    return work


def pack(summary):
    files = [Path("replicate_cdtrial.py"), Path("evaluate_cdtrial.py"),Path("data/licenses/MATH.txt")]
    files += [p for p in ROOT.rglob("*") if p.is_file() and "adapter" not in p.parts]
    files += [p for p in Path("data-cdtrial").glob("*") if p.is_file()]
    for source in SEEDS.values():
        for arm in original.ARMS:
            files += [source/arm/f for f in ("run.json","summary.json","history.json","reward_groups.jsonl")]
    with ZipFile("../b6-two-seed-results.zip","w",compression=ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path,path)


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--prepare-only",action="store_true")
    a=args.parse_args()
    manifest,rows=prepare()
    assert Counter(row["bucket"] for row in rows)=={"easy":48,"harder":48}
    print(f"Frozen {len(rows)} disjoint MATH test prompts, excluding MATH-500.",flush=True)
    if a.prepare_only:
        return
    original.SEED,original.DRAWS,original.BATCH=EVAL_SEED,DRAWS,BATCH
    evals,training={},{}
    for seed,source in SEEDS.items():
        original.ROOT=source
        training[str(seed)]={arm:original.train_summary(arm) for arm in original.ARMS}
        assert training[str(seed)]["fixed"]["questions_order"]==training[str(seed)]["gated"]["questions_order"]
        evals[str(seed)]={}
        for arm in original.ARMS:
            original.ROOT=configure(seed,arm,source)
            print(f"Evaluating training seed {seed}, arm {arm}",flush=True)
            evals[str(seed)][arm]=original.evaluate(arm,manifest,rows)
    pooled={arm:combine(evals,arm) for arm in original.ARMS}
    summary=dict(training=training,
        evaluation_per_seed={seed:per_caps(groups,True) for seed,groups in evals.items()},
        evaluation_averaged_across_seeds=per_caps(pooled,False),
        design=dict(hardware=device_info(),evaluation_draws_per_seed_and_prompt=DRAWS,
                    evaluation_seed=EVAL_SEED,decode_batch_prompts=BATCH,
                    gives_to_bootstrap="equal weight to each question, averaging across the two observed seeds",
                    uncertainty_limit="Intervals reflect prompt sampling conditional on these two training seeds."))
    dump(ROOT/"comparison.json",summary)
    pack(summary)
    for cap,result in summary["evaluation_averaged_across_seeds"].items():
        for label in ("all","harder"):
            values=result[label]
            print(cap,label, {arm:(values[arm]["pass1"],values[arm]["mean_tokens"]) for arm in original.ARMS},
                values["gated_minus_fixed"],flush=True)


if __name__=="__main__":
    main()

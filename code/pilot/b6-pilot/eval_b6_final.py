"""Freeze a MATH-500 subset and evaluate the four B6 arms under matched decoding."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import random
import re
from zipfile import ZIP_DEFLATED, ZipFile

import requests
from huggingface_hub import HfApi
from transformers import AutoTokenizer

import evaluate_cdtrial as ev
import replicate_cdtrial as rep
from core import digest, dump, write_jsonl
from grading import parsed
from runtime import frozen, model_override, rendered
from screening_pilot import FIGURE, normalize

ROOT = Path("runs/b6-math500")
BENCH = ROOT / "benchmark"
ARMS = ("grpo", "dr", "fixed", "gated")
SEEDS = (41, 73)
SOURCES = {"grpo":Path("runs/b6-baselines48"), "dr":Path("runs/b6-baselines48"),
           "fixed":Path("runs/cdtrial-expanded48"), "gated":Path("runs/cdtrial-expanded48")}
LEVELS = {1:16, 2:16, 3:16, 4:26, 5:26}
DATA_SEED = 24547
EVAL_SEED = 7133
CONTRASTS = (("dr", "grpo"), ("fixed", "dr"), ("gated", "fixed"), ("gated", "dr"))


def download():
    api = HfApi()
    info = api.dataset_info(rep.MATH500, revision=rep.MATH500_REV, files_metadata=True)
    assert info.sha == rep.MATH500_REV
    file = "test.jsonl"
    entry = next(item for item in info.siblings if item.rfilename == file)
    url = f"{api.endpoint}/datasets/{rep.MATH500}/resolve/{info.sha}/{file}"
    response = requests.get(url, timeout=(20, 60))
    response.raise_for_status()
    data = response.content
    if entry.lfs:
        assert hashlib.sha256(data).hexdigest() == entry.lfs.sha256
    else:
        assert hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == entry.blob_id
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    assert len(rows) == 500
    return rows, hashlib.sha256(data).hexdigest()


def prepare():
    if (BENCH / "manifest.json").exists():
        return frozen(BENCH, "dev")
    rows, source_sha256 = download()
    train_manifest, train = frozen("data-cdtrial-expanded48", "pilot")
    _, prior_dev = frozen("runs/cdtrial-replication/benchmark", "dev")
    excluded = {normalize(row["question"]) for row in train+prior_dev}
    tok = AutoTokenizer.from_pretrained(model_override() or "model", local_files_only=True)
    pools = {level:[] for level in LEVELS}
    excluded_counts = Counter()
    for index, row in enumerate(rows):
        level = re.fullmatch(r"(?:Level\s*)?([1-5])", str(row["level"]).strip(), flags=re.I)
        if not level:
            raise ValueError(f"Unexpected benchmark level: {row['level']}")
        level = int(level[1])
        question = row["problem"].strip()
        qkey = normalize(question)
        if not qkey or qkey in excluded or FIGURE.search(question):
            excluded_counts["duplicate_or_visual_prompt"] += 1
            continue
        excluded.add(qkey)
        gold = str(row["answer"]).strip()
        pools[level].append(dict(qid=f"math500-test-{index}", source="math500", question=question,
            gold=gold, level=level, published_id=row.get("unique_id"),
            bucket="easy" if level<=3 else "harder"))
    rng = random.Random(DATA_SEED)
    dev = []
    for level, quota in LEVELS.items():
        rng.shuffle(pools[level])
        batch = []
        for item in pools[level]:
            if not item["gold"] or not parsed(item["gold"]):
                excluded_counts["unparseable_reference_in_sampled_pool"] += 1
                continue
            try:
                rendered(tok,item)
            except ValueError:
                excluded_counts["prompt_over_limit_in_sampled_pool"] += 1
                continue
            batch.append(item)
            if len(batch)==quota:
                break
        assert len(batch)==quota, level
        dev.extend(batch)
    rng.shuffle(dev)
    assert len(dev)==100
    BENCH.mkdir(parents=True, exist_ok=True)
    write_jsonl(BENCH/"dev.jsonl", dev)
    manifest = dict(model=train_manifest["model"], revision=train_manifest["revision"],
        data_revisions={rep.MATH500:rep.MATH500_REV}, source_size=500, source_sha256=source_sha256,
        seed=DATA_SEED, level_counts=LEVELS, sample_basis="input availability and official level only",
        excluded_counts=excluded_counts, hashes={"dev":digest(dev)}, name="100-problem MATH-500 text subset")
    dump(BENCH/"manifest.json",manifest)
    return frozen(BENCH,"dev")


def train_source(seed, arm):
    return SOURCES[arm] / f"seed{seed}"


def training_record(seed, arm, expected_ids):
    folder = train_source(seed,arm) / arm
    configuration = json.loads((folder/"run.json").read_text())
    data = json.loads((folder/"summary.json").read_text())
    rollouts = [json.loads(line) for line in (folder/"reward_groups.jsonl").read_text().splitlines()]
    order = [entry["qid"] for entry in rollouts]
    assert configuration["arm"]==arm and configuration["seed"]==seed
    assert configuration["cap"]==2048 and configuration["micro"]==1
    assert data["steps"]==96 and data["measured_update"]
    assert len(order)==48 and set(order)==expected_ids
    return dict(**data, checkpoint_path=str(folder/"adapter"), generated_tokens=sum(sum(e["tokens"]) for e in rollouts),
        finish_cap=sum(sum(e["truncated"]) for e in rollouts),question_order=order,
        correct_rollouts=sum(sum(e["correct"]) for e in rollouts),zero_std_groups=sum(len(set(e["rewards"]))==1 for e in rollouts),
        hardware=configuration["hardware"])


def report_for(groups, per_adapter):
    result = {}
    for cap in ev.CAPS:
        result[cap] = {}
        for label in ("all","easy","harder"):
            cohort = {arm:[q for q in groups[arm] if label=="all" or q["bucket"]==label] for arm in ARMS}
            estimates = {arm:rep.summarize(cohort[arm],cap,per_adapter) for arm in ARMS}
            contrasts = {f"{after}_minus_{before}":ev.paired(cohort[before],cohort[after],cap)
                         for after,before in CONTRASTS}
            result[cap][label] = dict(metrics=estimates,contrasts=contrasts)
    return result


def zip_result():
    files=[Path(n) for n in ("eval_b6_final.py","run_b6_baselines.sh","evaluate_cdtrial.py","replicate_cdtrial.py",
                            "train.py","core.py","runtime.py","grading.py","sample.py","data/licenses/MATH.txt")]
    files.extend(Path("data-cdtrial-expanded48").glob("*"))
    files.extend(p for p in ROOT.rglob("*") if p.is_file() and "adapter" not in p.parts)
    for seed in SEEDS:
        for arm in ARMS:
            folder = train_source(seed,arm)/arm
            files.extend(folder/f for f in ("run.json","summary.json","history.json","reward_groups.jsonl"))
    tmp=Path("../b6-four-arm-math500-results.partial.zip")
    final=Path("../b6-four-arm-math500-results.zip")
    with ZipFile(tmp,"w",compression=ZIP_DEFLATED) as archive:
        for file in files:
            archive.write(file,file)
    tmp.replace(final)


def save_csv(report):
    path = ROOT/"summary.csv"
    with path.open("w", newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(("training_seed","cap","difficulty","arm","questions","responses","correct","pass_at_1","mean_tokens","truncated"))
        for seed, estimates in report.items():
            for cap,mapping in estimates.items():
                for difficulty, row in mapping.items():
                    for arm, d in row["metrics"].items():
                        writer.writerow((seed,cap,difficulty,arm,d["questions"],d["responses"],d["correct"],d["pass1"],d["mean_tokens"],d["truncated"]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare-only",action="store_true")
    args=p.parse_args()
    manifest,dev=prepare()
    assert Counter(r["level"] for r in dev)==LEVELS
    print(f"Frozen {len(dev)} MATH-500 test questions, reference split hash {manifest['hashes']['dev']}",flush=True)
    if args.prepare_only:
        return
    _,train=frozen("data-cdtrial-expanded48","pilot")
    expected_ids={r["qid"] for r in train}
    rep.ROOT=ROOT/"eval"
    ev.SEED,ev.DRAWS,ev.BATCH=EVAL_SEED,2,16
    training,evals={},{}
    for seed in SEEDS:
        label=str(seed)
        training[label]={arm:training_record(seed,arm,expected_ids) for arm in ARMS}
        assert all(record["question_order"]==training[label]["grpo"]["question_order"]
                   for record in training[label].values())
        evals[label]={}
        for arm in ARMS:
            ev.ROOT=rep.configure(seed,arm,train_source(seed,arm))
            print(f"Evaluating seed {seed}, arm {arm}",flush=True)
            evals[label][arm]=ev.evaluate(arm,manifest,dev)
    combined = {arm:rep.combine(evals,arm) for arm in ARMS}
    by_seed = {seed:report_for(groups,True) for seed,groups in evals.items()}
    by_seed["two_seed_mean"] = report_for(combined,False)
    report = dict(training=training,evaluation=by_seed,design=dict(
        primary="Level 4–5 Pass@1 and overall mean generated tokens at 2048",
        primary_contrast="gated minus fixed",secondary_caps=[512,1024],
        decoding_seed=EVAL_SEED,draws_per_question_per_seed=2,
        confidence_intervals="paired question bootstrap, conditional on two observed training seeds",
        equal_train_budget="same 48 prompts, 8 rollouts per prompt, 96 optimizer steps per arm and seed"))
    dump(ROOT/"comparison.json",report)
    save_csv(by_seed)
    zip_result()
    print(json.dumps(by_seed["two_seed_mean"][2048],indent=2),flush=True)


if __name__=="__main__":
    main()

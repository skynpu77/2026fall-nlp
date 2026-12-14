"""Bounded diagnostic: 16 fresh MATH-500 questions, two arms, two seeds, eight draws."""
import hashlib
import json
from math import comb
from pathlib import Path
import random
import re
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

from transformers import AutoTokenizer

import eval_b6_final as benchmark
import evaluate_cdtrial as engine
import replicate_cdtrial as rep
from core import digest, dump, write_jsonl
from grading import parsed
from runtime import frozen, model_override, rendered

ROOT = Path("runs/b6-pass8-small")
DATA = ROOT/"benchmark"
ARMS = ("fixed", "gated")
SEEDS = (41,73)
CAP = 2048
N = 8
K = (1,2,4,8)
DATA_SEED = 7128
EVAL_SEED = 45128


def prepare():
    if (DATA/"manifest.json").exists():
        return frozen(DATA,"dev")
    manifest,previous = frozen("runs/b6-math500/benchmark","dev")
    _,train = frozen("data-cdtrial-expanded48","pilot")
    _,pilot_dev = frozen("data-cdtrial","dev")
    _,earlier = frozen("runs/cdtrial-replication/benchmark","dev")
    seen = {benchmark.normalize(r["question"]) for r in previous+train+pilot_dev+earlier}
    rows,file_hash = benchmark.download()
    pools = {4:[],5:[]}
    for index,row in enumerate(rows):
        match = re.fullmatch(r"(?:Level\s*)?([45])",str(row["level"]).strip(),flags=re.I)
        if not match:
            continue
        level = int(match[1])
        q = row["problem"].strip()
        key = benchmark.normalize(q)
        if key in seen or not key or benchmark.FIGURE.search(q):
            continue
        seen.add(key)
        pools[level].append(dict(qid=f"math500-test-{index}", level=level,
            question=q,published_id=row.get("unique_id"),gold=str(row["answer"]).strip()))
    tokenizer = AutoTokenizer.from_pretrained(model_override() or "model",local_files_only=True)
    rng = random.Random(DATA_SEED)
    selected, reserve = [], []
    for level,items in pools.items():
        rng.shuffle(items)
        eligible = []
        for row in items:
            if not parsed(row["gold"]):
                continue
            try:
                rendered(tokenizer,row)
            except ValueError:
                continue
            eligible.append(row)
            if len(eligible)==16:
                break
        if len(eligible)!=16:
            raise RuntimeError(f"Too few new questions in Level {level}")
        selected.extend(eligible[:8])
        reserve.extend(eligible[8:])
    rng.shuffle(selected)
    DATA.mkdir(parents=True,exist_ok=True)
    write_jsonl(DATA/"dev.jsonl",selected)
    write_jsonl(DATA/"reserve.jsonl",reserve)
    dump(DATA/"manifest.json",dict(model=manifest["model"],revision=manifest["revision"],
        source_revision=rep.MATH500_REV,source_sha256=file_hash,seed=DATA_SEED,
        prior_math500_split=manifest["hashes"]["dev"],level_counts={4:8,5:8},
        hashes={"dev":digest(selected),"reserve":digest(reserve)}))
    return frozen(DATA,"dev")


def question_metrics(row):
    responses = [s["metrics"][str(CAP)] for s in row["samples"]]
    if len(responses)!=N:
        raise ValueError("Expected eight observations from one checkpoint")
    correct = sum(s["correct"] for s in responses)
    total_tokens = sum(s["tokens"] for s in responses)
    return {k:dict(pass_at_k=1-comb(N-correct,k)/comb(N,k),sampled_tokens=k*total_tokens/N) for k in K}


def scores_by_arm(rows):
    q = [question_metrics(r) for r in rows]
    return {k:{metric:mean(v[k][metric] for v in q) for metric in ("pass_at_k","sampled_tokens")} for k in K}


def paired(result,n):
    diffs={}
    qstats={s:{a:[question_metrics(q) for q in result[s][a]] for a in ARMS} for s in SEEDS}
    rng=random.Random(11423)
    resamples=[rng.choices(range(n),k=n) for _ in range(4000)]
    for k in K:
        diffs[k]={}
        for m in ("pass_at_k","sampled_tokens"):
            per_question=[mean(qstats[s]["gated"][i][k][m]-qstats[s]["fixed"][i][k][m] for s in SEEDS)
                          for i in range(n)]
            boot=sorted(mean(per_question[i] for i in group) for group in resamples)
            diffs[k][m]=dict(mean=mean(per_question),paired_question_bootstrap95=[boot[99],boot[3899]])
    return diffs


def main():
    manifest,dev = prepare()
    assert len(dev)==16 and all(sum(r["level"]==lv for r in dev)==8 for lv in (4,5))
    print(f"Frozen 16 untouched MATH-500 Level 4/5 questions: {manifest['hashes']['dev']}",flush=True)
    expected = json.loads(Path("../b6-svamp-1h/data/checkpoint-hashes.json").read_text())["adapters"]
    rep.ROOT = ROOT/"eval"
    engine.DRAWS,engine.BATCH,engine.CAPS,engine.SEED = N,4,(CAP,),EVAL_SEED
    result={}
    for seed in SEEDS:
        result[seed]={}
        for arm in ARMS:
            root=rep.configure(seed,arm,Path("runs/cdtrial-expanded48")/f"seed{seed}")
            stamp=json.loads((root/arm/"adapter-checksum.json").read_text())
            assert expected[str(seed)][arm]==stamp["sha256"]
            engine.ROOT=root
            print(f"Evaluating seed {seed}, {arm}.",flush=True)
            result[seed][arm]=engine.evaluate(arm,manifest,dev)
            assert [r["qid"] for r in result[seed][arm]]==[r["qid"] for r in dev]
    per_seed={s:{a:scores_by_arm(result[s][a]) for a in ARMS} for s in SEEDS}
    combined={a:{k:{m:mean(per_seed[s][a][k][m] for s in SEEDS)
                    for m in ("pass_at_k","sampled_tokens")} for k in K} for a in ARMS}
    losses={s:{a:{m:sum(
        obs["metrics"][str(CAP)]["truncated"] if m=="truncated" else obs["metrics"][str(CAP)]["status"]!="parsed"
        for row in result[s][a] for obs in row["samples"])
        for m in ("truncated","extract_failures")} for a in ARMS} for s in SEEDS}
    report=dict(questions=len(dev),generated_responses=16*N*len(ARMS)*len(SEEDS),
        decode_seed=EVAL_SEED,cap=CAP,seeds=per_seed,mean_across_seeds=combined,
        gated_minus_fixed=paired(result,len(dev)),diagnostics=losses,
        cost_definition="expected generated tokens in k sampled responses per question")
    dump(ROOT/"comparison.json",report)
    with ZipFile("../b6-pass8-small-results.zip","w",compression=ZIP_DEFLATED) as z:
        for f in sorted(ROOT.rglob("*")):
            if f.is_file() and not f.is_symlink() and "adapter" not in f.parts and not f.name.endswith(".tmp"):
                z.write(f,f)
        for p in ("eval_b6_pass8_small.py","eval_b6_final.py","evaluate_cdtrial.py","replicate_cdtrial.py",
                  "core.py","runtime.py","grading.py","sample.py","screening_pilot.py","prepare.py",
                  "requirements.txt","data/licenses/MATH.txt"):
            z.write(p,p)
    print((ROOT/"comparison.json").read_text(),flush=True)


if __name__=="__main__":
    main()

"""Evaluate the paired 48-prompt runs on the original frozen holdout."""
import json
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED,ZipFile

import replicate_cdtrial as rep
from core import centered,dump,shaped
from runtime import frozen

ROOT=Path("runs/cdtrial-expanded48")
BENCH=Path("runs/cdtrial-replication/benchmark")
ARMS=("fixed","gated")
SEEDS=(41,73)


def training_summary(seed,arm,train_ids):
    base=ROOT/f"seed{seed}"/arm
    run=json.loads((base/"run.json").read_text())
    summary=json.loads((base/"summary.json").read_text())
    records=[json.loads(line) for line in (base/"reward_groups.jsonl").read_text().splitlines()]
    assert run["seed"]==seed and run["arm"]==arm and run["cap"]==2048 and run["weight"]==.2
    assert summary["steps"]==96 and summary["measured_update"]
    qids=[r["qid"] for r in records]
    assert len(qids)==48 and set(qids)==train_ids
    contrast,middle=0,0
    for row in records:
        a,b=(centered(shaped(row["correct"],row["tokens"],mode)) for mode in ARMS)
        differs=any(abs(x-y)>1e-9 for x,y in zip(a,b))
        contrast+=differs
        middle+=differs and 2<=sum(row["correct"])<=4
    summary.update(question_order=qids,groups=len(qids),
        hist_correct_per_group=Counter(sum(r["correct"]) for r in records),
        groups_with_reward_contrast=contrast,middle_groups_with_reward_contrast=middle,
        generated_tokens=sum(sum(r["tokens"]) for r in records),
        truncated=sum(sum(r["truncated"]) for r in records))
    return summary


def compare_directions(old,new):
    result={}
    for cap in (512,1024,2048):
        result[cap]={}
        for k in ("all","easy","harder"):
            small=old[str(cap)][k]["gated_minus_fixed"]
            large=new[cap][k]["gated_minus_fixed"]
            result[cap][k]={metric:{
                "24_prompt_delta":small[metric]["mean"],
                "48_prompt_delta":large[metric]["mean"],
                "change_in_delta":large[metric]["mean"]-small[metric]["mean"]}
                for metric in ("pass1","mean_tokens")}
    return result


def main():
    manifest,dev=frozen(BENCH,"dev")
    train_manifest,train=frozen("data-cdtrial-expanded48","pilot")
    assert manifest["revision"]==train_manifest["revision"]
    assert len(dev)==96 and len(train)==48
    assert set(r["qid"] for r in train).isdisjoint(r["qid"] for r in dev)
    train_ids={r["qid"] for r in train}
    rep.ROOT=ROOT/"evaluation"
    rep.original.SEED,rep.original.DRAWS,rep.original.BATCH=rep.EVAL_SEED,rep.DRAWS,rep.BATCH
    summaries,evals={},{}
    for seed in SEEDS:
        source=ROOT/f"seed{seed}"
        label=str(seed)
        summaries[label]={arm:training_summary(seed,arm,train_ids) for arm in ARMS}
        assert summaries[label]["fixed"]["question_order"]==summaries[label]["gated"]["question_order"]
        evals[label]={}
        for arm in ARMS:
            rep.original.ROOT=rep.configure(seed,arm,source)
            print(f"Evaluating training seed {seed}, arm {arm}",flush=True)
            evals[label][arm]=rep.original.evaluate(arm,manifest,dev)
    pooled=rep.per_caps({arm:rep.combine(evals,arm) for arm in ARMS},False)
    per_seed={s:rep.per_caps(v,True) for s,v in evals.items()}
    old=json.loads(Path("runs/cdtrial-replication/comparison.json").read_text())
    report=dict(training=summaries,evaluation_per_seed=per_seed,evaluation_averaged_across_seeds=pooled,
        comparison_with_24_prompts=compare_directions(old["evaluation_averaged_across_seeds"],pooled),
        design=dict(training="same 48 prompts and 96 updates per arm, 2 updates per group",
            evaluation="identical 96-prompt holdout, same seed and draw order as 24-prompt runs",
            reserve="MATH-500 excluded",train_hash=train_manifest["hashes"]["pilot"],
            evaluate_hash=manifest["hashes"]["dev"]))
    dump(ROOT/"comparison.json",report)
    files=[Path(n) for n in ("expand_cd_data.py","run_expanded48.sh","evaluate_expanded48.py",
                            "replicate_cdtrial.py","evaluate_cdtrial.py","data/licenses/MATH.txt")]
    files.extend(Path("data-cdtrial-expanded48").glob("*"))
    files.extend(BENCH.glob("*"))
    files.extend(p for p in ROOT.rglob("*") if p.is_file() and "adapter" not in p.parts)
    with ZipFile("../b6-expanded48-results.zip","w",compression=ZIP_DEFLATED) as z:
        for path in files:
            z.write(path,path)
    for bucket in ("all","harder"):
        row=pooled[2048][bucket]
        print("2048",bucket,{a:(row[a]["pass1"],row[a]["mean_tokens"]) for a in ARMS},
              row["gated_minus_fixed"],flush=True)


if __name__=="__main__":
    main()

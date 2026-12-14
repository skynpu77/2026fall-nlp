"""Paired development evaluation of C and D after the small training run."""
import json
import math
import random
import statistics
import time
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import torch
from peft import PeftModel
from transformers import GenerationConfig, set_seed

from core import TEMPERATURE, TOP_P, digest, dump, centered, shaped
from grading import grade
from runtime import device_info, frozen, load_policy, model_override, rendered
from sample import trimmed

ROOT = Path("runs/cdtrial")
ARMS = ("fixed","gated")
CAPS = (512,1024,2048)
DRAWS = 4
BATCH = 4
SEED = 9127


def scored_samples(tok, seq, gold):
    ids, ended = trimmed(seq,tok.eos_token_id)
    scores = {}
    for cap in CAPS:
        cut = ids[:cap]
        text = tok.decode(cut,skip_special_tokens=True)
        label, extracted, state = grade(text,gold)
        scores[str(cap)] = dict(correct=label,tokens=len(cut),
            truncated=not (ended and len(ids)<=cap),answer=extracted,status=state)
    return dict(tokens_ids=ids,text=tok.decode(ids,skip_special_tokens=True),metrics=scores)


def evaluate(arm,manifest,rows):
    folder = ROOT/arm/"eval"
    folder.mkdir(exist_ok=True)
    adapter = ROOT/arm/"adapter"
    tok,base = load_policy(manifest, model_override())
    model = PeftModel.from_pretrained(base, str(adapter), is_trainable=False).to("cuda").eval()
    generator = GenerationConfig(do_sample=True,temperature=TEMPERATURE,top_p=TOP_P,top_k=0,
        max_new_tokens=max(CAPS),num_return_sequences=DRAWS,use_cache=True,
        pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id,bos_token_id=tok.bos_token_id)
    config = dict(arm=arm,model=manifest["model"],revision=manifest["revision"],
        seed=SEED,batch=BATCH,draws=DRAWS,caps=list(CAPS),data_hash=manifest["hashes"]["dev"],
        temperature=TEMPERATURE,top_p=TOP_P,hardware=device_info())
    if (folder/"config.json").exists() and json.loads((folder/"config.json").read_text())!=config:
        raise ValueError("Evaluation config changed")
    dump(folder/"config.json",config)
    result = []
    for i in range(0,len(rows),BATCH):
        batch = rows[i:i+BATCH]
        qids = [r["qid"] for r in batch]
        path = folder/f"batch-{i//BATCH:03}.json"
        if path.exists():
            data = json.loads(path.read_text())
            assert data["qids"]==qids
        else:
            inp = tok([rendered(tok,r) for r in batch],padding=True,return_tensors="pt",
                      add_special_tokens=False,return_token_type_ids=False).to("cuda")
            set_seed(int(digest([SEED,qids])[:8],16))
            start=time.perf_counter()
            with torch.inference_mode():
                out=model.generate(**inp,generation_config=generator)[:,inp.input_ids.shape[1]:].cpu().tolist()
            elapsed = time.perf_counter()-start
            assert len(out)==len(batch)*DRAWS
            groups = [dict(**row,samples=[scored_samples(tok,seq,row["gold"])
                       for seq in out[j*DRAWS:(j+1)*DRAWS]]) for j,row in enumerate(batch)]
            data = dict(qids=qids,groups=groups,seconds=elapsed)
            dump(path,data)
        result.extend(data["groups"])
        print(f"{arm} evaluated {len(result)}/{len(rows)} prompts",flush=True)
    del model,base
    torch.cuda.empty_cache()
    return result


def stats(groups, cap):
    steps = [[entry["metrics"][str(cap)] for entry in row["samples"]] for row in groups]
    flat = [s for samples in steps for s in samples]
    return dict(questions=len(groups),responses=len(flat),correct=sum(s["correct"] for s in flat),
        pass1=statistics.mean(s["correct"] for s in flat),pass4=statistics.mean(any(s["correct"] for s in g) for g in steps),
        mean_tokens=statistics.mean(s["tokens"] for s in flat),truncated=sum(s["truncated"] for s in flat))


def paired(groups_c,groups_d,cap,seed=5501):
    acc,toks = [],[]
    for a,b in zip(groups_c,groups_d,strict=True):
        assert a["qid"]==b["qid"]
        c,d = ([s["metrics"][str(cap)] for s in q["samples"]] for q in (a,b))
        acc.append(statistics.mean(y["correct"]-x["correct"] for x,y in zip(c,d)))
        toks.append(statistics.mean(y["tokens"]-x["tokens"] for x,y in zip(c,d)))
    rng = random.Random(seed)
    size = len(acc)
    samples = [rng.choices(range(size),k=size) for _ in range(4000)]
    def result(values):
        vals=sorted(sum(values[i] for i in idx)/size for idx in samples)
        return dict(mean=statistics.mean(values),paired_question_bootstrap95=[vals[99],vals[3899]])
    return {"pass1":result(acc),"mean_tokens":result(toks)}


def train_summary(arm):
    root = ROOT/arm
    rows=[json.loads(line) for line in (root/"reward_groups.jsonl").read_text().splitlines()]
    result=json.loads((root/"summary.json").read_text())
    assert result["steps"]==48 and result["measured_update"] and len(rows)==24
    eligible = different = 0
    for row in rows:
        a,b=[centered(shaped(row["correct"],row["tokens"],method)) for method in ARMS]
        contrast=any(abs(x-y)>1e-9 for x,y in zip(a,b))
        different+=contrast
        eligible+=contrast and 2<=sum(row["correct"])<=4
    result.update(groups=len(rows),questions_order=[x["qid"] for x in rows],
        correct_count_histogram=Counter(sum(x["correct"]) for x in rows),
        nonconstant_rewards=sum(len(set(x["rewards"]))>1 for x in rows),
        fixed_gated_advantage_different_on_same_rollouts=different,
        middle_groups_with_difference=eligible,
        generated_tokens=sum(sum(x["tokens"]) for x in rows),
        truncated=sum(sum(x["truncated"]) for x in rows))
    return result


def main():
    train = {arm:train_summary(arm) for arm in ARMS}
    assert train["fixed"]["questions_order"]==train["gated"]["questions_order"], "Training prompt order differs"
    manifest,rows = frozen("data-cdtrial","dev")
    _,train_rows = frozen("data-cdtrial","pilot")
    assert len(rows)==32 and {r["qid"] for r in rows}.isdisjoint(r["qid"] for r in train_rows)
    assert set(train["fixed"]["questions_order"])=={r["qid"] for r in train_rows}
    evals = {arm:evaluate(arm,manifest,rows) for arm in ARMS}
    stats_by_cap = {}
    for cap in CAPS:
        stats_by_cap[cap] = {}
        for bucket in ("all","easy","harder"):
            groups = {arm:[r for r in evals[arm] if bucket=="all" or r["bucket"]==bucket] for arm in ARMS}
            stats_by_cap[cap][bucket] = {**{arm:stats(groups[arm],cap) for arm in ARMS},
                                      "gated_minus_fixed":paired(groups["fixed"],groups["gated"],cap)}
    dump(ROOT/"comparison.json",dict(training=train,evaluation=stats_by_cap,
        comparison_budget="48 optimizer steps, same 24 on-policy prompt groups, two updates per group",
        eval_budget_note="Short budgets are the first 512 or 1024 tokens of the same 2048-token draw."))
    files = [Path(f) for f in ("prepare_cdtrial.py","evaluate_cdtrial.py","cdtrial-fixed.exit","cdtrial-gated.exit",
        "cdtrial-fixed.log","cdtrial-gated.log","data/licenses/MATH.txt")]
    files.extend(Path("data-cdtrial").glob("*"))
    files.extend(p for p in ROOT.rglob("*") if p.is_file() and "adapter" not in p.parts)
    with ZipFile("../b6-cdtrial-results.zip","w",compression=ZIP_DEFLATED) as archive:
        for f in files:
            archive.write(f,f)
    print((ROOT/"comparison.json").read_text())


if __name__=="__main__":
    main()

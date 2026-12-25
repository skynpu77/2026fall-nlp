"""Validate coverage and report paired accuracy, generation cost, and uncertainty."""
import argparse
import csv
import math
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np

from core import digest, dump
from generate import EVAL_CHUNK as CHUNK, evaluation_rows, load_shard
from runtime import frozen
from spec import (ARMS, BOOT_SEED, CAPS, CHECKPOINTS, DRAWS, EVAL_SEED, OUT, ROOT, SEEDS, STEPS, jobs, read, sha)

CONTRASTS = (("D","E"),)
BOOTSTRAPS = 10000
REPORT = OUT/"report"


def check_training():
    manifest, prompts = frozen(OUT/"train_data","train")
    check = read(OUT/"training_check.json")
    ids = {row["qid"] for row in prompts}
    assert check["identical_rollouts"] and len(ids)*2 == STEPS
    order = {}
    config_by_seed = {}
    result = []
    for seed, arm in jobs():
        path = OUT/"training"/f"s{seed}"/arm
        config = read(path/"config.json")
        info = read(path/"summary.json")
        expected = manifest["lambda_E"] if arm=="E" else .2
        assert config["manifest_hash"] == digest(prompts) and config["lambda_value"] == expected
        assert config["arm"] == arm and config["reward"] == ARMS[arm] and config["seed"] == seed
        matched = {k:v for k,v in config.items() if k not in ("lambda_value","arm","reward")}
        assert matched == config_by_seed.setdefault(seed,matched)
        assert info["steps"] == STEPS and info["rollout_groups"]*2 == STEPS and info["adapter_update_l2"] > 0
        assert info["entropy_nats"] > 0 and 0 <= info["policy_clip_ratio"] <= 1
        assert len(info["qid_order"]) == len(ids) and set(info["qid_order"]) == ids
        assert order.setdefault(seed,info["qid_order"]) == info["qid_order"]
        for step in CHECKPOINTS:
            checkpoint = path/f"checkpoint-{step}"
            assert read(checkpoint/"complete.json")["adapter_sha256"] == sha(checkpoint/"adapter_model.safetensors")
        assert info["adapter_sha256"] == sha(path/"adapter"/"adapter_model.safetensors")
        result.append(dict(seed=seed, arm=arm, lambda_value=expected, **info))
    dump(OUT/"training_coverage.json",dict(jobs=result, count=len(result), lambda_E=manifest["lambda_E"]))
    print(f"Verified {len(result)} training jobs at {STEPS} steps with {len(SEEDS)} shared prompt orders",flush=True)


def unbiased_pass(n, c, k):
    return 1.0 - (math.comb(n-c,k)/math.comb(n,k) if n-c>=k else 0.0)


def read_evaluation(split, rows, seed, arm, root=OUT):
    step = STEPS
    name = split
    expected_sha = read(root/"training"/f"s{seed}"/arm/"summary.json")["adapter_sha256"]
    path = root/"evaluation"/f"s{seed}"/arm/name
    config = read(path/"config.json")
    info = read(path/"complete.json")
    draws = DRAWS[split]
    assert config["data_hash"] == digest(rows) and config["adapter"] == expected_sha
    assert config["generation_seed"] == EVAL_SEED and config["draws"] == draws and config["chunk"] == CHUNK
    assert config["seed"] == seed and config["arm"] == arm and config["step"] == step
    assert config["caps"] == list(CAPS) and config["backend"] == read(root/"engine_check.json")["backend"]
    expected = (len(rows)+CHUNK-1)//CHUNK
    assert info == dict(questions=len(rows), draws=draws, shards=expected)
    assert len(list(path.glob("*.json.gz")))==expected
    result = []
    elapsed = 0.0
    for start in range(0,len(rows),CHUNK):
        part = load_shard(path/f"{start//CHUNK:05d}.json.gz",rows[start:start+CHUNK],draws)
        elapsed += part["seconds"]
        result.extend(part["groups"])
    assert [r["qid"] for r in result]==[r["qid"] for r in rows]
    metrics = {}
    for cap in CAPS:
        hits = np.empty(len(rows),dtype=int)
        lengths = np.empty(len(rows))
        truncated = np.empty(len(rows))
        missing = np.empty(len(rows))
        unparsed = np.empty(len(rows))
        recovered = np.zeros(len(rows))
        extracted_after_cap = np.zeros(len(rows))
        for i, (row, expected_row) in enumerate(zip(result,rows,strict=True)):
            assert all(row[k] == v for k,v in expected_row.items())
            samples = [s["metrics"][str(cap)] for s in row["samples"]]
            full = [s["metrics"][str(CAPS[-1])] for s in row["samples"]]
            hits[i] = sum(s["correct"] for s in samples)
            lengths[i] = sum(s["tokens"] for s in samples)/draws
            truncated[i] = sum(s["truncated"] for s in samples)/draws
            missing[i] = sum(s["status"]=="missing" for s in samples)/draws
            unparsed[i] = sum(s["status"]=="unparsed" for s in samples)/draws
            recovered[i] = sum(a["truncated"] and not a["correct"] and b["correct"]
                               for a,b in zip(samples,full,strict=True))/draws
            extracted_after_cap[i] = sum(a["truncated"] and a["status"]!="parsed" and b["status"]=="parsed"
                                         for a,b in zip(samples,full,strict=True))/draws
        metrics[cap] = dict(lengths=lengths,truncated=truncated,missing=missing,unparsed=unparsed,
                            wrong_prefix_to_correct_full=recovered, extracted_after_cap=extracted_after_cap)
        for k in (1,2,4,8,16,32):
            if k<=draws:
                metrics[cap][f"pass@{k}"] = np.array([unbiased_pass(draws,int(c),k) for c in hits])
    return metrics, elapsed


def paired_bootstrap(after, before, strata, absolute, seed=BOOT_SEED, count=BOOTSTRAPS):
    """Resample seed and within-stratum prompt indices with all arms paired."""
    assert after.shape == before.shape
    n_seeds, n_questions = after.shape
    random = np.random.default_rng(seed)
    strata = np.asarray(strata)
    groups = [np.flatnonzero(strata==s) for s in np.unique(strata)]
    q_counts = [len(g) for g in groups]
    assert sum(q_counts) == n_questions
    conditional = np.empty(count)
    hierarchical = np.empty(count)

    def delta(a, b):
        return a-b if absolute else a/b-1

    for start in range(0,count,200):
        batch = min(200,count-start)
        prompts = np.concatenate([random.choice(g,size=(batch,len(g)),replace=True) for g in groups],axis=1)
        seeds = random.integers(0,n_seeds,size=(batch,n_seeds))
        sampled = (seeds[:,:,None],prompts[:,None,:])
        a = after[sampled].mean(axis=(1,2))
        b = before[sampled].mean(axis=(1,2))
        hierarchical[start:start+batch] = delta(a,b)
        a = after.mean(axis=0)[prompts].mean(axis=1)
        b = before.mean(axis=0)[prompts].mean(axis=1)
        conditional[start:start+batch] = delta(a,b)
    seed_delta = delta(after.mean(axis=1),before.mean(axis=1))
    return dict(point=float(delta(after.mean(),before.mean())),
                paired_seed_and_question_ci95=np.quantile(hierarchical,[.025,.975]).tolist(),
                paired_question_only_ci95=np.quantile(conditional,[.025,.975]).tolist(),
                per_seed=dict(zip(SEEDS,map(float,seed_delta))),
                per_seed_range=[float(seed_delta.min()),float(seed_delta.max())])


def describe(data, rows, split):
    draws = DRAWS[split]
    cohorts = {"all":np.arange(len(rows))}
    for fld in ("level","source","problem_type"):
        for value in sorted({str(r[fld]) for r in rows if r.get(fld) is not None}):
            cohorts[f"{fld}={value}"] = np.array([i for i,r in enumerate(rows) if str(r.get(fld))==value])
    output = {}
    for cap in CAPS:
        output[cap] = {}
        for name, idx in cohorts.items():
            totals = {}
            seed_estimates = {}
            for arm in ARMS:
                values = {key:np.stack([data[s,arm][cap][key][idx] for s in SEEDS])
                          for key in data[SEEDS[0],arm][cap]}
                totals[arm] = {key:float(value.mean()) for key,value in values.items()}
                seed_estimates[arm] = {seed:{key:float(value[j].mean()) for key,value in values.items()}
                                       for j,seed in enumerate(SEEDS)}
            output[cap][name] = dict(questions=len(idx), responses_per_checkpoint=len(idx)*draws,
                                     mean_by_arm=totals, estimates_by_seed=seed_estimates)
    return output


def plot(comparison):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for name in ("pareto","pass_at_k"):
        fig, ax = plt.subplots(figsize=(7.4,4.5), constrained_layout=True)
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="both",color="#e1e5eb",linewidth=.7)
        metrics = comparison["suites"]["hard"][2048]["all"]["mean_by_arm"]
        colors = dict(zip(ARMS,["#c96e21","#1e7063","#9e3c66"]))
        if name=="pareto":
            xy = {arm:(row["lengths"],100*row["pass@1"]) for arm,row in metrics.items()}
            frontier = [(x,y) for x,y in sorted(xy.values())
                        if not any(a<=x and b>=y and (a<x or b>y) for a,b in xy.values())]
            if len(frontier)>1:
                ax.plot(*zip(*frontier),color="#88939e",linewidth=1,linestyle="--")
            for arm,(x,y) in xy.items():
                ax.scatter([x],[y],c=colors[arm],s=58,zorder=3)
                ax.annotate(arm,(x,y),xytext=(5,5),textcoords="offset points",color=colors[arm])
            ax.set(xlabel="Mean generated tokens per response",ylabel="Pass@1 (%)")
            ax.margins(x=.14,y=.14)
        else:
            ks = (1,2,4,8)
            for arm,row in metrics.items():
                ax.plot([row["lengths"]*k for k in ks],[100*row[f"pass@{k}"] for k in ks],
                         marker="o",label=arm,color=colors[arm])
            ax.set(xscale="log",xlabel="Expected cumulative generated tokens for k draws",
                   ylabel="Pass@k (%)")
            ax.legend(ncols=2,frameon=False,loc="lower right")
        ax.set_title("Hard MATH confirmation set · 64 questions, 2 seeds",loc="left")
        fig.savefig(REPORT/f"{name}.pdf")
        fig.savefig(REPORT/f"{name}.png",dpi=200)
        plt.close(fig)


def training_curves():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(7.4,5.8), sharex=True, constrained_layout=True)
    xs = np.arange(1, STEPS//2+1)
    for arm, color in zip(ARMS, ("#1e7063","#9e3c66"), strict=True):
        entropy, lengths = [], []
        for seed in SEEDS:
            root = OUT/"training"/f"s{seed}"/arm
            steps = [read(root/"steps"/f"{i:04d}.json") for i in range(1,STEPS+1)]
            rollouts = [read(root/"rollouts"/f"{i:04d}.json") for i in range(STEPS//2)]
            entropy.append([(a["entropy_nats_sum"]+b["entropy_nats_sum"])/
                            (a["valid_tokens"]+b["valid_tokens"])
                            for a,b in zip(steps[::2],steps[1::2],strict=True)])
            lengths.append([np.mean(r["tokens"]) for r in rollouts])
        for ax, data in zip(axes,(entropy,lengths),strict=True):
            # The point at x averages the most recent five prompt groups.
            smoothed = np.array([[np.mean(row[max(0,i-4):i+1]) for i in range(len(row))] for row in data])
            ax.plot(xs,smoothed.mean(axis=0),color=color,label=arm)
            ax.fill_between(xs,smoothed.min(axis=0),smoothed.max(axis=0),color=color,alpha=.14)
    axes[0].set_ylabel("Policy entropy (nats/token)")
    axes[1].set(xlabel="Training prompt groups",ylabel="Mean generated tokens")
    axes[0].legend(frameon=False)
    fig.savefig(REPORT/"training_curves.pdf")
    fig.savefig(REPORT/"training_curves.png",dpi=200)
    plt.close(fig)


def case_study(hard, stats):
    diff = np.stack([stats[s,"D"][2048]["pass@1"]-stats[s,"E"][2048]["pass@1"] for s in SEEDS])
    averaged = diff.mean(axis=0)
    rows = []
    for sign in (1,-1):
        order = sorted(range(len(averaged)),key=lambda i:(-sign*averaged[i],hard[i]["qid"]))
        for i in order[:5]:
            q = hard[i]
            if sign*averaged[i] <= 0:
                continue
            seed_idx = int(np.argmax(sign*diff[:,i]))
            seed = SEEDS[seed_idx]
            offset, index = divmod(i,CHUNK)
            shard = f"{offset:05d}.json.gz"
            batch = hard[offset*CHUNK:(offset+1)*CHUNK]
            paired = {}
            for arm in ("D","E"):
                path = OUT/"evaluation"/f"s{seed}"/arm/"hard"/shard
                samples = load_shard(path,batch,DRAWS["hard"])["groups"][index]["samples"]
                examples = {}
                for draw, sample in enumerate(samples):
                    full = sample["metrics"]["2048"]
                    label = ("correct" if full["correct"] else "truncated_wrong" if full["truncated"]
                             else full["status"] if full["status"] != "parsed" else "complete_wrong")
                    if label not in examples:
                        examples[label] = dict(draw=draw, text=sample["text"], result=full)
                paired[arm] = examples
            rows.append(dict(**q, difference=float(averaged[i]), by_seed=dict(zip(SEEDS,diff[:,i].tolist())),
                             selected_seed=seed, shard=shard, index=index, examples=paired))
    dump(REPORT/"case_index.json",rows)


def writing(comparison):
    primary = comparison["primary"]
    acc = primary["pass@1"]
    relative = primary["token_change_relative"]
    token = primary["mean_tokens"]
    acc_lo, acc_hi = acc["paired_seed_and_question_ci95"]
    length_lo, length_hi = relative["paired_seed_and_question_ci95"]
    if acc_lo>0 and length_hi<.05:
        conclusion = "门控组达到预设的准确率收益标准，生成 token 相对增幅低于 +5%。"
    elif token["paired_seed_and_question_ci95"][1]<0 and acc_lo>-.02:
        conclusion = "门控组达到预设的省 token 标准，难题准确率的下降小于 2 个百分点。"
    elif acc_lo>-.02 and acc_hi<.02 and length_lo>-.05 and length_hi<.05:
        conclusion = "两项区间都落在预设等效范围内。"
    else:
        conclusion = "本轮区间未满足预设的准确率收益、省 token 或等效标准。"
    total = comparison["timing"]
    suite = comparison["suites"]["hard"][2048]["all"]["mean_by_arm"]
    lines = ["# B6 确认实验 · Qwen2.5-7B-Instruct", "",
             f"主比较为门控惩罚 D 对固定惩罚 E。难题 64 道，训练种子 2 个，每题每个 checkpoint 8 次生成。",
             "", f"E 的固定 λ = {comparison['lambda_E']:.6f}。沿用原模型的校准值，7B 上未重新配平扣分。",
             "", f"难题 Pass@1 差为 {100*acc['point']:+.2f} 个百分点，95% 配对区间 "
                 f"[{100*acc_lo:+.2f}, {100*acc_hi:+.2f}]。生成 token 相对变化为 "
                 f"{100*relative['point']:+.2f}%，95% 配对区间 [{100*length_lo:+.2f}%, {100*length_hi:+.2f}%]。",
             "", conclusion, "", "| 方法 | 难题 Pass@1 | 难题 Pass@8 | 每次生成 token |",
             "|---|---:|---:|---:|"]
    for arm, d in suite.items():
        lines.append(f"| {arm} | {d['pass@1']:.2%} | {d['pass@8']:.2%} | {d['lengths']:.1f} |")
    lines.extend(["", f"训练 GPU 尝试共计 {total['train_process_hours']:.2f} 小时。"
                 f"正式评测解码 {total['confirm_decode_hours']:.2f} 小时。",
                 "", "区间同时重采训练种子和题目，并在方法之间共享抽样。题目按来源和难度分层。"
                 "同一题的多次生成用于估计该题的 Pass@k。",
                 "", "各训练种子、来源、难度、截断和解析失败明细见 comparison.json 和 per_seed.csv。"
                 "两种子设计对跨种子变动的区间估计较粗，主结论以配对区间为准。"])
    (REPORT/"README.md").write_text("\n".join(lines)+"\n")


def archive():
    folder = ROOT/"archive"
    folder.mkdir(exist_ok=True)
    final = folder/"b6-6h-full.tar.gz"
    tmp = final.with_suffix(".tmp")
    include = ("code","inputs","logs","run","README.md","run_pipeline.sh","b6-6h-protocol.md")
    files = []
    for name in include:
        path = ROOT/name
        files.extend([path] if path.is_file() else path.rglob("*"))
    with tarfile.open(tmp,"w:gz",compresslevel=1) as archive_file:
        for item in sorted(files):
            if not item.is_file() or "__pycache__" in item.parts or item.suffix in (".tmp",".partial"):
                continue
            archive_file.add(item,arcname=item.relative_to(ROOT),recursive=False)
    tmp.replace(final)
    dump(folder/"manifest.json",dict(archive=final.name, bytes=final.stat().st_size, sha256=sha(final)))


def analyze():
    check_training()
    train = read(OUT/"training_coverage.json")
    REPORT.mkdir(exist_ok=True)
    reports = {}
    decode_seconds = {}
    prediction_rows = []
    for name in DRAWS:
        rows = evaluation_rows(name)
        data = {}
        decode_seconds[name] = 0.0
        for seed,arm in jobs():
            data[seed,arm], elapsed = read_evaluation(name,rows,seed,arm)
            decode_seconds[name] += elapsed
        reports[name] = describe(data,rows,name)
        for cap, subsets in reports[name].items():
            for label, suite in subsets.items():
                for arm in ARMS:
                    for seed,row in suite["estimates_by_seed"][arm].items():
                        prediction_rows.append(dict(suite=name, cohort=label, cap=cap, seed=seed, arm=arm,
                                                    questions=suite["questions"], draws=DRAWS[name], **row))
        if name=="hard":
            strata = [f"{r['source']}:{r['level']}" for r in rows]
            contrasts = {}
            for after,before in CONTRASTS:
                metrics = {}
                for field, key, absolute in (("pass@1","pass@1",True),("mean_tokens","lengths",True),
                                              ("token_change_relative","lengths",False),("pass@8","pass@8",True)):
                    left = np.stack([data[s,after][2048][key] for s in SEEDS])
                    right = np.stack([data[s,before][2048][key] for s in SEEDS])
                    metrics[field] = paired_bootstrap(left,right,strata,absolute)
                contrasts[f"{after}-{before}"] = metrics
            case_study(rows,data)
    fields = list(dict.fromkeys(key for row in prediction_rows for key in row))
    with (REPORT/"per_seed.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(prediction_rows)
    comparison = dict(lambda_E=train["lambda_E"], primary=contrasts["D-E"],
        hard_contrasts=contrasts, suites=reports, timing=dict(
            train_process_hours=sum(a.get("elapsed_seconds",0.) for r in train["jobs"] for a in r["training_attempts"])/3600,
            committed_step_hours=sum(r["committed_steps_seconds"] for r in train["jobs"])/3600,
            confirm_decode_hours=sum(decode_seconds.values())/3600),
        bootstrap=dict(draws=BOOTSTRAPS, seed=BOOT_SEED, within_question_strata=["source","level"]))
    dump(REPORT/"comparison.json",comparison)
    plot(comparison)
    training_curves()
    writing(comparison)
    dump(REPORT/"coverage.json", dict(training_jobs=len(train["jobs"]),
         training_steps_per_job=STEPS, confirmation_responses=sum(
             reports[name][2048]["all"]["responses_per_checkpoint"]*len(train["jobs"])
             for name in ("hard","easy","svamp")),
         report_hash=sha(REPORT/"comparison.json")))
    archive()
    print("Completed hard and supplementary evaluation coverage checks, paired analysis, and archive.",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("training","all"))
    {"training":check_training,"all":analyze}[parser.parse_args().stage]()

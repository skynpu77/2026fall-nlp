"""Evaluate the eight B6 adapters on the frozen 100-question SVAMP split."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

import evaluate_cdtrial as engine
from core import dump
from grading import parsed
from runtime import device_info, frozen

HOME = Path(__file__).resolve().parent
ARMS = ("grpo", "dr", "fixed", "gated")
SEEDS = (41, 73)
CAP = 2048
EVAL_SEED = 35128
DRAWS = 2
ADAPTER_ROOT = {
    "grpo": "runs/b6-baselines48", "dr": "runs/b6-baselines48",
    "fixed": "runs/cdtrial-expanded48", "gated": "runs/cdtrial-expanded48",
}


def check_hash(path, expected):
    if not path.is_file():
        raise FileNotFoundError(f"Missing required checkpoint file: {path}")
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for required file: {path}")
    return path


def check_data():
    manifest, rows = frozen(HOME / "data", "dev")
    if len(rows) != 100 or len({row["question"] for row in rows}) != 100:
        raise ValueError("The frozen SVAMP split must contain 100 distinct questions")
    for row in rows:
        if not parsed(row["gold"]):
            raise ValueError(f"Unparseable gold answer on {row['qid']}")
    print(f"SVAMP: {len(rows)} questions, hash {manifest['hashes']['dev']}", flush=True)
    return manifest, rows


def preflight(project):
    hashes = json.loads((HOME / "data/checkpoint-hashes.json").read_text())
    model = project / "model"
    for name, value in hashes["model"].items():
        check_hash(model / name, value)
    paths = {}
    for seed in SEEDS:
        for arm in ARMS:
            folder = project / ADAPTER_ROOT[arm] / f"seed{seed}" / arm / "adapter"
            value = hashes["adapters"][str(seed)][arm]
            check_hash(folder / "adapter_model.safetensors", value)
            if not (folder / "adapter_config.json").is_file():
                raise FileNotFoundError(f"Missing PEFT configuration in {folder}")
            paths[seed,arm] = (folder, value)
    print(f"Verified the base files and all {len(paths)} adapters.", flush=True)
    return model, paths, device_info()


def link_adapter(root, arm, path, checksum):
    directory = root / arm
    directory.mkdir(parents=True, exist_ok=True)
    link = directory / "adapter"
    if not link.is_symlink():
        link.symlink_to(path, target_is_directory=True)
    if link.resolve() != path.resolve():
        raise ValueError(f"Existing adapter link points elsewhere: {link}")
    stamp = directory / "checkpoint.json"
    saved = dict(sha256=checksum)
    if stamp.exists() and json.loads(stamp.read_text()) != saved:
        raise ValueError(f"Adapter changed since evaluation began: {directory}")
    dump(stamp, saved)


def combine_groups(by_seed, arm):
    combined = []
    sequences = [by_seed[seed][arm] for seed in SEEDS]
    for group in zip(*sequences, strict=True):
        if len({row["qid"] for row in group}) != 1:
            raise ValueError("Sample order differs between seeds")
        combined.append({**group[0], "samples": [s for row in group for s in row["samples"]]})
    return combined


def summarize(groups):
    summary = engine.stats(groups, CAP)
    summary["pass2"] = summary.pop("pass4")
    summary["extract_failures"] = sum(
        sample["metrics"][str(CAP)]["status"] != "parsed"
        for row in groups for sample in row["samples"]
    )
    return summary


def summarize_results(by_seed):
    estimates = {str(seed):{arm:summarize(by_seed[seed][arm]) for arm in ARMS} for seed in SEEDS}
    combined = {arm:combine_groups(by_seed, arm) for arm in ARMS}
    totals = {}
    for arm, groups in combined.items():
        total = summarize(groups)
        # Pass@2 takes two draws from one fixed checkpoint, then averages over training seeds.
        total["pass2"] = mean(estimates[str(seed)][arm]["pass2"] for seed in SEEDS)
        assert total["questions"] == 100 and total["responses"] == 400
        totals[arm] = total
    contrasts = {
        f"{a}_minus_{b}":engine.paired(combined[b], combined[a], CAP)
        for a,b in (("gated","fixed"),("fixed","dr"),("dr","grpo"))
    }
    return dict(per_seed=estimates, two_seed_mean=totals, paired_contrasts=contrasts,
                primary="gated minus fixed", inference_cap=CAP, inference_seed=EVAL_SEED,
                samples_per_question_per_checkpoint=DRAWS,
                uncertainty="question bootstrap conditional on the two observed training seeds")


def write_results(out, report):
    dump(out/"comparison.json", report)
    fields = ("questions","responses","correct","pass1","pass2","mean_tokens","truncated","extract_failures")
    with (out/"summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("training_seed","arm",*fields))
        entries = {**report["per_seed"], "two_seed_mean":report["two_seed_mean"]}
        for seed, arms in entries.items():
            for arm, row in arms.items():
                writer.writerow((seed,arm,*(row[key] for key in fields)))
    path = out.parent/f"{out.name}-results.zip"
    tmp = path.with_suffix(".partial.zip")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as bundle:
        for file in sorted(out.rglob("*")):
            if file.is_file() and not file.is_symlink() and "adapter" not in file.relative_to(out).parts                     and file.name != ".lock" and not file.name.endswith(".tmp"):
                bundle.write(file, Path("results")/file.relative_to(out))
        for file in sorted((HOME/"data").iterdir()):
            if file.is_file():
                bundle.write(file, Path("data")/file.name)
        for name in ("evaluate_svamp.py","freeze_svamp.py","evaluate_cdtrial.py","core.py",
                     "grading.py","runtime.py","sample.py","requirements.txt","run.sh","README.md"):
            bundle.write(HOME/name, Path("code")/name)
    tmp.replace(path)
    print(f"Results in {path}", flush=True)
    print(json.dumps(report["two_seed_mean"], indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, default=HOME.parent/"b6-pilot")
    p.add_argument("--out", type=Path, default=HOME/"runs/svamp100")
    p.add_argument("--batch-prompts", type=int, choices=range(1,17), default=16)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--verify-data", action="store_true")
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    manifest, rows = check_data()
    if args.verify_data:
        return
    model, adapters, hw = preflight(args.project_root.resolve())
    print(json.dumps(hw), flush=True)
    if args.check:
        return
    os.environ["B6_LOCAL_MODEL"] = str(model)
    engine.DRAWS, engine.BATCH, engine.CAPS, engine.SEED = DRAWS, args.batch_prompts, (CAP,), EVAL_SEED
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out/".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SystemExit("This evaluation directory already has a runner") from error
        design = dict(dataset=manifest["hashes"]["dev"], seed=EVAL_SEED, draws=DRAWS, cap=CAP,
                      batch_prompts=args.batch_prompts, device=hw)
        path = out/"design.json"
        if path.exists() and json.loads(path.read_text()) != design:
            raise ValueError("Existing run configuration differs. Specify a fresh --out.")
        dump(path, design)
        if args.smoke:
            root = out/"seed41"
            link_adapter(root,"fixed",*adapters[41,"fixed"])
            engine.ROOT = root
            groups = engine.evaluate("fixed",manifest,rows[:args.batch_prompts])
            print(json.dumps(summarize(groups), indent=2), flush=True)
            return
        results = {}
        for seed in SEEDS:
            results[seed] = {}
            for arm in ARMS:
                root = out/f"seed{seed}"
                link_adapter(root,arm,*adapters[seed,arm])
                engine.ROOT = root
                print(f"Evaluating seed {seed}, {arm}.", flush=True)
                results[seed][arm] = engine.evaluate(arm,manifest,rows)
        write_results(out,summarize_results(results))


if __name__ == "__main__":
    main()

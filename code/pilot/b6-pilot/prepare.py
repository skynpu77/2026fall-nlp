"""Freeze a stratified training subset, pilot prefix and disjoint development set."""
import argparse
import hashlib
import io
import random
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import requests
from huggingface_hub import HfApi

from core import MODEL, digest, dump, last_box, write_jsonl
from grading import parsed

GSM = "openai/gsm8k"
MATH = "DigitalLearningGmbH/MATH-lighteval"


def make_splits(gsm, math_data, seed):
    rng = random.Random(seed)
    seen = set()
    buckets = {k: [] for k in ("gsm", 1, 2, 3)}
    skipped = Counter()
    for source, rows in (("gsm", gsm), ("math", math_data)):
        for i, row in enumerate(rows):
            if source == "gsm":
                question = row["question"].strip()
                gold = row["answer"].rpartition("####")[2].strip() if "####" in row["answer"] else ""
                level = None
            else:
                match = re.fullmatch(r"(?:Level\s*)?([123])", str(row["level"]).strip(), flags=re.I)
                if not match:
                    continue
                level = int(match[1])
                question = row["problem"].strip()
                gold = last_box(row["solution"])
            key = " ".join(question.split()).casefold()
            if not key or not gold or key in seen:
                skipped[source] += 1
                continue
            seen.add(key)
            buckets[level or source].append(dict(qid=f"{source}-train-{i}", source=source,
                                                  question=question, gold=gold, level=level))
    for rows in buckets.values():
        rng.shuffle(rows)
    # Round-robin among the three MATH levels, and alternate the two data sources.
    def take(key):
        while buckets[key]:
            row = buckets[key].pop()
            if parsed(row["gold"]):
                return row
            skipped[row["source"]] += 1
        raise ValueError(f"Insufficient eligible rows in stratum {key}")
    def draw(n):
        out = []
        for i in range(n // 2):
            out.extend((take("gsm"), take(1 + i % 3)))
        return out
    train, dev = draw(2000), draw(200)
    return train, dev, dict(skipped)


def download_rows(api, repo, filename):
    info = api.dataset_info(repo, files_metadata=True)
    entry = next(f for f in info.siblings if f.rfilename == filename)
    url = f"{api.endpoint}/datasets/{repo}/resolve/{info.sha}/{filename}"
    response = requests.get(url, timeout=(15, 90))
    response.raise_for_status()
    payload = response.content
    if len(payload) != entry.size or (entry.lfs and hashlib.sha256(payload).hexdigest() != entry.lfs.sha256):
        raise ValueError(f"Invalid parquet download for {repo}")
    return info.sha, pq.read_table(io.BytesIO(payload)).to_pylist()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="data")
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    out = Path(args.out)
    if (out / "manifest.json").exists():
        raise SystemExit("Frozen split exists. Reuse it, or choose a new --out.")
    out.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    gsm_rev, gsm = download_rows(api, GSM, "main/train-00000-of-00001.parquet")
    math_rev, math_data = download_rows(api, MATH, "data/train-00000-of-00001.parquet")
    revisions = {GSM: gsm_rev, MATH: math_rev}
    revision = api.model_info(MODEL).sha
    train, dev, skipped = make_splits(gsm, math_data, args.seed)
    files = {"train": train, "dev": dev, "pilot": train[:320]}
    for name, rows in files.items():
        write_jsonl(out / f"{name}.jsonl", rows)
    dump(out / "manifest.json", dict(seed=args.seed, model=MODEL, revision=revision,
         data_revisions=revisions, skipped=skipped, hashes={k: digest(v) for k,v in files.items()}))
    print(f"Frozen in {out}: train 2000, dev 200, pilot 320 (first 64 balanced).")


if __name__ == "__main__":
    main()

"""Rebuild the frozen 100-question SVAMP split from source and old result archives."""
import argparse
import hashlib
import json
import random
from decimal import Decimal
from pathlib import Path
from zipfile import ZipFile

from core import digest, dump, write_jsonl

REVISION = "78e727689e1c1bebfc4be39c446898e8e10b0518"
SHA256 = "5be77703a6d891ae476d7c082787ad361392aa02453b132516cdd5f4e7934e3e"
SOURCE = f"https://raw.githubusercontent.com/arkilpatel/SVAMP/{REVISION}/SVAMP.json"
SEED = 6128
BENCHMARKS = {
    "b6-four-arm-math500-results.zip": (
        "data-cdtrial-expanded48/pilot.jsonl", "runs/b6-math500/benchmark/dev.jsonl",
    ),
    "b6-two-seed-results.zip": (
        "data-cdtrial/pilot.jsonl", "data-cdtrial/dev.jsonl",
        "runs/cdtrial-replication/benchmark/dev.jsonl",
    ),
    "b6-aligned2048-results.zip": ("runs/screen45/candidates.json",),
    "b6-level34-results.zip": ("data-level34/pilot.jsonl",),
    "b6-pilot.zip": ("b6-pilot/data/train.jsonl", "b6-pilot/data/dev.jsonl"),
}


def normalize(question):
    return " ".join(question.split()).casefold()


def earlier_questions(directory):
    texts = set()
    hashes = {}
    for archive, paths in BENCHMARKS.items():
        with ZipFile(directory / archive) as bundle:
            for path in paths:
                raw = bundle.read(path)
                hashes[f"{archive}/{path}"] = hashlib.sha256(raw).hexdigest()
                rows = json.loads(raw) if path.endswith(".json") else [
                    json.loads(line) for line in raw.splitlines() if line.strip()
                ]
                texts.update(normalize(row["question"]) for row in rows)
    return texts, hashes


def freeze(raw, previous, output):
    payload = raw.read_bytes()
    if hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError("Unexpected upstream dataset content")
    source = json.loads(payload, parse_float=Decimal)
    assert len(source) == 1000
    reject, overlap_hashes = earlier_questions(previous)
    seen = set(reject)
    rows = []
    for item in source:
        question = item["Body"].strip() + "\n" + item["Question"].strip()
        key = normalize(question)
        if key in seen:
            continue
        seen.add(key)
        answer = Decimal(str(item["Answer"]))
        if not answer.is_finite():
            raise ValueError(f"Invalid reference: {item['ID']}")
        rows.append(dict(
            qid=f"svamp-{item['ID']}", source_id=item["ID"], source="svamp",
            problem_type=item["Type"], question=question, gold=format(answer.normalize(), "f"),
        ))
    random.Random(SEED).shuffle(rows)
    chosen = rows[:100]
    assert len(chosen) == len({row["qid"] for row in chosen}) == 100
    assert not any(normalize(row["question"]) in reject for row in chosen)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output/"dev.jsonl", chosen)
    dump(output/"manifest.json", dict(
        model="Qwen/Qwen2.5-Math-1.5B-Instruct",
        revision="aafeb0fc6f22cbf0eaeed126eff8be45b0360a35",
        dataset="SVAMP", source_commit=REVISION, source_url=SOURCE, source_sha256=SHA256,
        source_count=len(source), eligible_after_exact_deduplication=len(rows), count=100,
        selection_seed=SEED, overlap_exclusion_inputs=overlap_hashes, hashes={"dev":digest(chosen)},
    ))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", required=True, type=Path)
    p.add_argument("--prior-results", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    freeze(a.raw, a.prior_results, a.out)

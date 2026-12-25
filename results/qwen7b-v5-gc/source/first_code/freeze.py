"""Build and lock the independent splits before any new model outputs are generated."""
import argparse
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from decimal import Decimal
from difflib import SequenceMatcher

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from core import digest, last_box, read_jsonl, write_jsonl
from grading import parsed
from runtime import model_override, rendered
from spec import DATA_SEED, INPUT, META, OUT, SVAMP_REV, lock, read, sha

FIGURE = re.compile(
    r"\[\s*(?:asy|tikz)\s*\]|\\includegraphics|"
    r"(?:figure|diagram|graph)\s+(?:shown|below|above|to the right|to the left)|"
    r"as shown(?:\s|[.,;:])", re.I)
SVAMP_SHA = "5be77703a6d891ae476d7c082787ad361392aa02453b132516cdd5f4e7934e3e"
AUDIT = "near_duplicate_candidates.jsonl"
REJECT = "exclusions.jsonl"
SPLITS = ("hard", "easy", "svamp", "dev", "candidates")


def key(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def shingles(text):
    words = re.findall(r"\w+|[^\w\s]", text)
    return set(zip(words, words[1:], words[2:])) if len(words) >= 12 else set()


class Similar:
    def __init__(self, rows):
        self.rows = []
        self.lookup = defaultdict(list)
        for row in rows:
            self.add(row)

    def add(self, row):
        text = key(row["question"])
        words = shingles(text)
        index = len(self.rows)
        self.rows.append((text, words, row))
        for word in words:
            self.lookup[word].append(index)

    def match(self, text):
        words = shingles(text)
        if not words:
            return None
        counts = Counter(index for word in words for index in self.lookup.get(word, ()))
        for index, common in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
            possible, other_words, prior = self.rows[index]
            jaccard = common / (len(words) + len(other_words) - common)
            if jaccard < .70 or min(len(text), len(possible)) / max(len(text), len(possible)) < .89:
                continue
            ratio = SequenceMatcher(None, text, possible, autojunk=False).ratio()
            if ratio >= .92:
                return prior, round(jaccard, 5), round(ratio, 5)
        return None


def math_row(raw, i, source):
    level = re.fullmatch(r"(?:Level\s*)?([1-5])", str(raw["level"]).strip(), flags=re.I)
    result = dict(qid=f"{source}-{i}", source=source, question=raw["problem"].strip(),
                  gold=raw["answer"].strip() if source == "math500-test" else last_box(raw["solution"]),
                  level=int(level[1]) if level else None, subject=raw.get("subject", raw.get("type")))
    if "unique_id" in raw:
        result["published_id"] = raw["unique_id"]
    return result


def audit():
    plan = OUT/"data"
    plan.mkdir(parents=True, exist_ok=True)
    if (plan/"manifest.json").exists():
        raise ValueError("Evaluation and candidate splits are already locked")
    sources = read(INPUT/"math_sources.json")
    for name, entry in sources.items():
        if sha(INPUT/name) != entry["sha256"]:
            raise ValueError(f"Source hash differs: {name}")
    if sha(INPUT/"svamp.json") != SVAMP_SHA:
        raise ValueError("SVAMP source hash differs")
    prior = read_jsonl(INPUT/"prior.jsonl")
    dev = read_jsonl(INPUT/"dev.jsonl")
    assert len(dev) == len({r["qid"] for r in dev}) == 96
    old_ids = {r["qid"] for r in prior + dev}
    exact = {key(r["question"]): r["qid"] for r in prior + dev}
    math500 = [math_row(r, i, "math500-test") for i, r in enumerate(read_jsonl(INPUT/"math500.jsonl"))]
    test = [math_row(r, i, "math-test") for i, r in enumerate(pq.read_table(INPUT/"math_test.parquet").to_pylist())]
    train = [math_row(r, i, "math-train") for i, r in enumerate(pq.read_table(INPUT/"math_train.parquet").to_pylist())]
    assert (len(math500),len(test),len(train)) == (500,5000,7500)
    math500_exact = {key(r["question"]): r["qid"] for r in math500}
    math500_near = Similar(math500)
    test_exact = {key(r["question"]): r["qid"] for r in test + math500}
    tok = AutoTokenizer.from_pretrained(model_override(), local_files_only=True)
    prior_near = Similar(r for r in prior + dev if r["qid"].startswith(("math", "m500")))
    selected_near = Similar(())
    rejected, near_audit = [], []

    def reject(row, stage, cause, other=None):
        rejected.append(dict(qid=row["qid"], stage=stage, cause=cause, other=other))

    def near_exclusion(row, stage, lookup):
        match = lookup.match(key(row["question"]))
        if match is None:
            return False
        prior_row, jaccard, ratio = match
        reject(row, stage, "near_duplicate", prior_row["qid"])
        near_audit.append(dict(stage=stage, qid=row["qid"], other_id=prior_row["qid"],
                               jaccard=jaccard, ratio=ratio,
                               question=row["question"], other_question=prior_row["question"]))
        return True

    def eligible(row, stage, lookups=(), extra_exact=None):
        text = key(row["question"])
        if row["qid"] in old_ids or text in exact:
            reject(row, stage, "prior_or_selected_exact", exact.get(text))
        elif extra_exact is not None and text in extra_exact:
            reject(row, stage, "source_exact_overlap", extra_exact[text])
        elif not text or FIGURE.search(row["question"]):
            reject(row, stage, "unusable_or_visual")
        elif not row["gold"] or not parsed(row["gold"]):
            reject(row, stage, "unparseable_gold")
        else:
            try:
                rendered(tok, row)
            except ValueError:
                reject(row, stage, "prompt_above_1024")
                return False
            return not any(near_exclusion(row, stage, lookup) for lookup in lookups)
        return False

    rng = random.Random(DATA_SEED)
    rng.shuffle(test)
    rng.shuffle(math500)
    buckets = {4: [], 5: []}
    easy, svamp = [], []
    for collection, is_math500 in ((math500, True), (test, False)):
        for row in collection:
            level = row["level"]
            if level is None or (not is_math500 and level < 4):
                continue
            if level >= 4 and len(buckets[level]) == 160:
                continue
            lookups = [prior_near, selected_near]
            if not is_math500:
                lookups.insert(0, math500_near)
            if not eligible(row, "math500" if is_math500 else "math_test", lookups,
                            extra_exact=None if is_math500 else math500_exact):
                continue
            exact[key(row["question"])] = row["qid"]
            selected_near.add(row)
            (easy if level <= 3 else buckets[level]).append(row)
    hard = buckets[4] + buckets[5]
    rng.shuffle(hard)
    rng.shuffle(easy)
    assert {k: len(v) for k, v in buckets.items()} == {4:160, 5:160}
    assert easy

    for item in read(INPUT/"svamp.json"):
        number = Decimal(str(item["Answer"]))
        if not math.isfinite(number):
            raise ValueError(item["ID"])
        row = dict(qid=f"svamp-{item['ID']}", source="svamp", source_id=item["ID"],
                   question=item["Body"].strip() + "\n" + item["Question"].strip(),
                   gold=format(number.normalize(), "f"), problem_type=item["Type"])
        if eligible(row, "svamp"):
            exact[key(row["question"])] = row["qid"]
            svamp.append(row)
    rng.shuffle(svamp)
    assert svamp

    rng.shuffle(train)
    candidates = []
    for row in train:
        if row["level"] is None or not eligible(row, "train", (selected_near,), extra_exact=test_exact):
            continue
        exact[key(row["question"])] = row["qid"]
        candidates.append(row)
    assert len(candidates) >= 384
    groups = dict(hard=hard, easy=easy, svamp=svamp, dev=dev, candidates=candidates)
    all_rows = [r for group in groups.values() for r in group]
    assert len(all_rows) == len({r["qid"] for r in all_rows}) == len({key(r["question"]) for r in all_rows})
    for split, rows in groups.items():
        write_jsonl(plan/f"{split}.jsonl", rows)
    write_jsonl(plan/AUDIT, near_audit)
    write_jsonl(plan/REJECT, rejected)
    manifest = dict(**META, seed=DATA_SEED, source_files=sources,
                    svamp=dict(revision=SVAMP_REV, sha256=SVAMP_SHA), 
                    prior_inputs={p:sha(INPUT/p) for p in ("dev.jsonl","prior.jsonl","prior_members.json")},
                    hashes={k:digest(v) for k,v in groups.items()},
                    counts={k:len(v) for k,v in groups.items()},
                    hard_sources=Counter(f"{r['source']}:L{r['level']}" for r in hard),
                    rejection_counts=Counter(f"{r['stage']}:{r['cause']}" for r in rejected),
                    near_rule="same-normalized token trigram Jaccard >= .70 and text similarity >= .92; exclude conservatively",
                    near_duplicates_hash=digest(near_audit), rejected_hash=digest(rejected))
    lock(plan/"proposal.json", manifest)
    print(manifest, flush=True)


def finalize():
    plan = OUT/"data"
    manifest = read(plan/"proposal.json")
    for name, expected in manifest["hashes"].items():
        assert digest(read_jsonl(plan/f"{name}.jsonl")) == expected
    for filename, field in ((AUDIT,"near_duplicates_hash"), (REJECT,"rejected_hash")):
        assert digest(read_jsonl(plan/filename)) == manifest[field]
    lock(plan/"manifest.json", manifest)
    print(f"Frozen independent splits: {manifest['counts']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit","lock"))
    {"audit":audit, "lock":finalize}[parser.parse_args().stage]()

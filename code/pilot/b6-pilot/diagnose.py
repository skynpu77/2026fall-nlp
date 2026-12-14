"""Recompute rewards on identical answers; no model or GPU needed."""
import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path
from statistics import mean

from core import GROUP, centered, dump, shaped, write_jsonl


def report(groups, out, weight=.2, scale=128):
    if not groups:
        raise ValueError("No completed question groups")
    details, pairs, audit_pool, counts = [], [], [], Counter()
    gen_sec = tokens = trunc = failures = successes = 0
    for row in groups:
        answers = row["samples"]
        if len(answers) != GROUP:
            raise ValueError(f"Incomplete group {row['qid']}")
        lengths = [s["tokens"] for s in answers]
        correct = [s["correct"] for s in answers]
        k = sum(correct)
        adv = {arm: centered(shaped(correct, lengths, arm, weight, scale))
               for arm in ("dr", "fixed", "gated")}
        delta = mean(abs(c-d) for c, d in zip(adv["fixed"], adv["gated"]))
        active = any(abs(a-b)>1e-9 for a,b in zip(adv["dr"],adv["gated"]))
        details.append(dict(qid=row["qid"], source=row["source"], correct_count=k,
                            mean_tokens=mean(lengths), fixed_gated_adv_l1=delta, gated_active=active))
        counts[k] += 1
        tokens += sum(lengths)
        successes += k
        gen_sec += row["generation_seconds"]
        trunc += sum(s["truncated"] for s in answers)
        failures += sum(s["status"] != "parsed" for s in answers)
        for j,s in enumerate(answers):
            audit_pool.append(dict(qid=row["qid"], source=row["source"], question=row["question"],
                                   gold=row["gold"], sample=j, **s))
        good = [s for s in answers if s["correct"]]
        if 2 <= k <= 4 and max(s["tokens"] for s in good) > min(s["tokens"] for s in good):
            pairs.append(dict(qid=row["qid"], question=row["question"], gold=row["gold"], correct_count=k,
                              shorter=min(good,key=lambda s:s["tokens"]), longer=max(good,key=lambda s:s["tokens"])))
    rng = random.Random(2026)
    rng.shuffle(pairs)
    rng.shuffle(audit_pool)
    # Stratify for manual review, including parsing failures and truncations.
    strata = {}
    for s in audit_pool:
        key = (s["source"],s["status"],s["truncated"],s["correct"])
        strata.setdefault(key, []).append(s)
    audit = []
    while len(audit) < min(40, len(audit_pool)):
        for items in strata.values():
            if items and len(audit)<40:
                audit.append(items.pop())
    flat_n = len(groups)*GROUP
    summary = dict(questions=len(groups), responses=flat_n, correct_fraction=successes/flat_n,
                   mean_tokens=tokens/flat_n, truncated_fraction=trunc/flat_n, extract_failure_fraction=failures/flat_n,
                   different_adv_groups=sum(d["fixed_gated_adv_l1"]>1e-9 for d in details),
                   gated_active_groups=sum(d["gated_active"] for d in details),
                   mean_fixed_gated_adv_l1=mean(d["fixed_gated_adv_l1"] for d in details),
                   eligible_long_short_pairs=len(pairs), correct_count_histogram={k:counts[k] for k in range(GROUP+1)},
                   generated_tokens=tokens, generation_seconds=gen_sec, decoding_tokens_per_second=tokens/gen_sec if gen_sec else None,
                   weight=weight, scale=scale)
    out.mkdir(parents=True, exist_ok=True)
    dump(out / "summary.json", summary)
    with (out / "groups.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=details[0])
        writer.writeheader()
        writer.writerows(details)
    write_jsonl(out / "manual_pairs.jsonl", pairs[:20])
    write_jsonl(out / "grading_audit.jsonl", audit)
    dump(out / "by_correct_count.json", [
        dict(correct_count=k, n=counts[k], mean_fixed_gated_adv_l1=mean(
            d["fixed_gated_adv_l1"] for d in details if d["correct_count"]==k))
        for k in range(GROUP+1) if counts[k]])
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="runs/base", type=Path)
    p.add_argument("--weight", type=float, default=.2)
    p.add_argument("--scale", type=int, default=128)
    a = p.parse_args()
    groups = [json.loads(f.read_text()) for f in sorted((a.run / "groups").glob("*.json"))]
    print(json.dumps(report(groups, a.run/"diagnostics", a.weight, a.scale), indent=2))

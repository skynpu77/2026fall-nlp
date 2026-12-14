"""Post-hoc reward audit, Python 3 standard library only.

Run: python3 audit_allocation.py /path/to/directory/with/both/tarballs
The input is the unmodified experiment archive. No model weights are loaded.
"""
import gzip
import json
import sys
import tarfile
from math import isclose
from pathlib import Path


def read_groups(folder):
    groups = {"calibration": [], "D": [], "E": []}
    switches, example = [], []
    with tarfile.open(folder / "b6-6h-results.tar.gz") as archive:
        lam = json.load(archive.extractfile("run/train_data/manifest.json"))["lambda_E"]
        for part in range(6):
            with archive.extractfile(f"run/calibration/{part:05d}.json.gz") as raw:
                shard = json.loads(gzip.decompress(raw.read()))
            for question in shard["groups"]:
                samples = [s["metrics"]["2048"] for s in question["samples"]]
                assert len(samples) == 16
                counts = [sum(m["correct"] for m in samples[j:j+8]) for j in (0, 8)]
                if (counts[0] > 4) != (counts[1] > 4):
                    switches.append(question["qid"])
                for start in (0, 8):
                    batch = samples[start:start + 8]
                    if question["qid"] == "math-train-5491":
                        lengths = [m["tokens"] for m in batch if m["correct"]]
                        weight = .2 * max(0, len(lengths) / 4 - 1)
                        example.append(dict(correct=len(lengths), shortest=min(lengths),
                                            longest=max(lengths), gold=question["gold"],
                                            max_deduction=weight * min(1., (max(lengths)-min(lengths))/128)))
                    groups["calibration"].append((
                        [m["correct"] for m in batch], [m["tokens"] for m in batch], None))
    with tarfile.open(folder / "b6-final-adapters.tar.gz") as archive:
        for member in archive:
            if "/rollouts/" not in member.name or not member.name.endswith(".json"):
                continue
            arm = member.name.split("/")[3]
            entry = json.load(archive.extractfile(member))
            groups[arm].append((entry["correct"], entry["tokens"], entry["rewards"]))
    assert all(len(batch) == 96 for batch in groups.values())
    return lam, groups, switches, example


def center(values):
    return [x - sum(values) / len(values) for x in values]


def sign(value):
    return int(value > 1e-10) - int(value < -1e-10)


def audit(lam, groups, switches, example):
    # In each row both formulas are evaluated on the SAME lengths and grades.
    output = {}
    for source, batch in groups.items():
        result = {"histogram": [0] * 9, "groups": [0] * 3, "sign_mismatches": 0, "D_signs_minus_zero_plus": [0] * 3}
        for name in ("C", "D", "E"):
            result[name] = {"deductions": [0.] * 3, "abs_centered_change": [0.] * 3,
                            "penalized": 0, "active_groups": 0, "mixed_gaps": []}
        for hits, lengths, logged in batch:
            assert len(hits) == len(lengths) == 8
            count = sum(hits)
            bucket = 0 if count <= 4 else 1 if count < 8 else 2
            result["groups"][bucket] += 1
            result["histogram"][count] += 1
            anchor = min((n for n, r in zip(lengths, hits) if r), default=0)
            excess = [r * min(1., max(0, n - anchor) / 128) for r, n in zip(hits, lengths)]
            coeffs = {"C": 0.2, "D": 0.2 * max(0, count / 4 - 1), "E": lam}
            adv = {}
            for name, coeff in coeffs.items():
                penalty = [coeff * z for z in excess]
                rewards = [r - p for r, p in zip(hits, penalty)]
                if source == name:
                    assert all(isclose(a, b, abs_tol=1e-10) for a, b in zip(rewards, logged))
                adv[name] = center(rewards)
                if 0 < count < 8:
                    correct = [a for a, hit in zip(adv[name], hits) if hit]
                    wrong = [a for a, hit in zip(adv[name], hits) if not hit]
                    gap = sum(correct) / len(correct) - sum(wrong) / len(wrong)
                    assert isclose(gap, 1 - sum(penalty) / count, abs_tol=1e-10)
                    result[name]["mixed_gaps"].append(gap)
                result[name]["deductions"][bucket] += sum(penalty)
                result[name]["abs_centered_change"][bucket] += sum(map(abs, center(penalty)))
                result[name]["penalized"] += sum(p > 0 for p in penalty)
                result[name]["active_groups"] += int(sum(penalty) > 0)
            for d, e in zip(adv["D"], adv["E"]):
                result["sign_mismatches"] += int(sign(d) != sign(e))
                result["D_signs_minus_zero_plus"][sign(d) + 1] += 1
        for name in ("C", "D", "E"):
            row = result[name]
            gaps = row.pop("mixed_gaps")
            row["mean_gap_in_mixed_groups"] = sum(gaps) / len(gaps)
            row["total"] = sum(row["deductions"])
            row["all_correct_share"] = row["deductions"][2] / row["total"]
            row["total_abs_centered_change"] = sum(row["abs_centered_change"])
        output[source] = result
    base = output["calibration"]
    assert isclose(base["D"]["total"], base["E"]["total"], abs_tol=1e-10)
    base["reallocated_fraction"] = base["D"]["all_correct_share"] - base["E"]["all_correct_share"]
    base["centered_reduction_relative"] = 1 - (base["D"]["total_abs_centered_change"]
                                               / base["E"]["total_abs_centered_change"])
    return {"lambda_E": lam, "buckets": ["0-4", "5-7", "8"], "source": output,
            "calibration_on_off_switches": sorted(switches), "die_problem": example}


if __name__ == "__main__":
    print(json.dumps(audit(*read_groups(Path(sys.argv[1]))), indent=2))

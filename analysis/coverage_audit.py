"""Rebuild the paired coverage and gate-sensitivity diagnostics with Python 3.

Usage: python3 coverage_audit.py /path/to/folder/with/the/two/result/archives
The folder should contain b6-6h-results.tar.gz and b6-hard256-results.tar.gz.
Each count uses archived verifier outcomes. No model weights or GPU are needed.
"""
import argparse
import collections
import gzip
import json
from pathlib import Path
import re
import tarfile


SEEDS = (41, 73)
ARMS = ("D", "E")
CAPS = (512, 1024, 2048)


def read_archive(path, n):
    records, configs = {}, {}
    with tarfile.open(path) as archive:
        for entry in archive:
            match = re.fullmatch(
                r"run/evaluation/s(41|73)/([DE])/hard/(\d+\.json\.gz|config\.json)",
                entry.name,
            )
            if not match:
                continue
            seed, arm, name = match.groups()
            seed = int(seed)
            stream = archive.extractfile(entry)
            if name == "config.json":
                configs[seed, arm] = json.load(stream)
                continue
            for group in json.loads(gzip.decompress(stream.read()))["groups"]:
                key = (seed, arm, group["qid"])
                assert key not in records and len(group["samples"]) == 8
                records[key] = [s["metrics"] for s in group["samples"]]
    assert len(configs) == len(SEEDS) * len(ARMS)
    for field in ("generation_seed", "temperature", "top_p", "backend", "data_hash"):
        assert len({c[field] for c in configs.values()}) == 1
    assert all(c["draws"] == 8 and c["step"] == 96 and c["caps"] == list(CAPS)
               for c in configs.values())
    qs = {key[2] for key in records}
    assert len(qs) == n
    assert set(records) == {(s, a, q) for s in SEEDS for a in ARMS for q in qs}
    return records, {key: c["adapter"] for key, c in configs.items()}, qs


def audit(rows, qs):
    hits = {cap: {key: sum(r[str(cap)]["correct"] for r in samples)
                  for key, samples in rows.items()} for cap in CAPS}
    solved = {key: c > 0 for key, c in hits[2048].items()}
    labels = ("neither", "E only", "D only", "both")

    def outcome(s, q):
        return labels[2 * solved[s, "D", q] + solved[s, "E", q]]

    cells = collections.Counter(outcome(s, q) for s in SEEDS for q in qs)
    patterns = collections.Counter(tuple(outcome(s, q) for s in SEEDS) for q in qs)
    unsolved = {q for q in qs if all(outcome(s, q) == "neither" for s in SEEDS)}
    total = sum(r["2048"]["tokens"] for samples in rows.values() for r in samples)
    missed = sum(r["2048"]["tokens"] for k, v in rows.items() if k[2] in unsolved for r in v)
    print(f"\n{len(qs)} problems, {sum(cells.values())} paired problem-seed cells")
    print("Pass@8 by cell:", dict(sorted(cells.items())))
    print("Pass@8 by problem, in seed order 41, 73:", dict(sorted(patterns.items())))
    print("Tokens on problems no adapter solved / all tokens:", missed, "/", total)
    for arm in ARMS:
        samples = [r for k, v in rows.items() if k[1] == arm for r in v]
        stats = [(int(r["2048"]["correct"]), r["2048"]["tokens"]) for r in samples]
        for h in [0, 1]:
            lens = [t for c, t in stats if c == h]
            print(arm, "correct =", h, "n, mean tokens, token share:",
                  len(lens), sum(lens) / len(lens), sum(lens) / sum(t for c, t in stats))
        recovered = [r for r in samples if not r["1024"]["correct"] and r["2048"]["correct"]]
        print(arm, "prefix errors recovered at full budget by earlier status:",
              dict(collections.Counter(r["1024"]["status"] for r in recovered)))
        print(arm, "Pass@1 by prefix:", {cap: sum(r[str(cap)]["correct"] for r in samples)
                                         / len(samples) for cap in CAPS})
        # With eight draws, the gate is positive for at least five hits.
        gates = {cap: {k: max(0, c - 4) / 4 for k, c in h.items() if k[1] == arm}
                 for cap, h in hits.items()}
        print(arm, "gate active by cap:",
              {cap: sum(x > 0 for x in g.values()) for cap, g in gates.items()})
        for cap in CAPS[:-1]:
            changes = collections.Counter((x > 0, gates[2048][k] > 0)
                                          for k, x in gates[cap].items())
            weight = sum(x != gates[2048][k] for k, x in gates[cap].items())
            print(arm, cap, "to 2048, off->on, on->off, any weight change:",
                  changes[False, True], changes[True, False], weight)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    first, a, old = read_archive(folder / "b6-6h-results.tar.gz", 64)
    second, b, new = read_archive(folder / "b6-hard256-results.tar.gz", 256)
    assert a == b and old.isdisjoint(new)
    audit(first, old)
    audit(second, new)

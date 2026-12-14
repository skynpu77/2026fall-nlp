"""Verify the archive's files and frozen inputs using the standard library."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPLITS = {
    "b6-pilot/data": {"train": 2000, "dev": 200, "pilot": 320},
    "b6-pilot/data-level34": {"pilot": 64},
    "b6-pilot/data-cdtrial": {"pilot": 24, "dev": 32},
    "b6-pilot/data-cdtrial-expanded48": {"pilot": 48},
    "b6-pilot/runs/cdtrial-replication/benchmark": {"dev": 96},
    "b6-pilot/runs/b6-math500/benchmark": {"dev": 100},
    "b6-pilot/runs/b6-pass8-small/benchmark": {"dev": 16, "reserve": 16},
    "b6-svamp-1h/data": {"dev": 100},
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def verify_splits():
    frozen = {}
    for name, splits in SPLITS.items():
        folder = ROOT / name
        manifest = json.loads((folder / "manifest.json").read_text())
        for split, count in splits.items():
            with (folder / f"{split}.jsonl").open(encoding="utf-8") as stream:
                rows = [json.loads(line) for line in stream if line.strip()]
            if len(rows) != count or len({row["qid"] for row in rows}) != count:
                raise ValueError(f"Unexpected split or duplicate question ID: {name}/{split}")
            if digest(rows) != manifest["hashes"][split]:
                raise ValueError(f"Split hash mismatch: {name}/{split}")
            frozen[name, split] = {row["qid"] for row in rows}

    primary = frozen["b6-pilot/runs/b6-math500/benchmark", "dev"]
    pass8 = frozen["b6-pilot/runs/b6-pass8-small/benchmark", "dev"]
    reserve = frozen["b6-pilot/runs/b6-pass8-small/benchmark", "reserve"]
    if primary & (pass8 | reserve) or pass8 & reserve:
        raise ValueError("MATH-500 primary / Pass@8 / reserve splits share an ID")
    return len(frozen)


def main():
    entries = (ROOT / "SHA256SUMS").read_text().splitlines()
    for line in entries:
        expected, name = line.split("  ", maxsplit=1)
        path = ROOT / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"File checksum mismatch: {name}")
        if path.suffix == ".py":
            ast.parse(path.read_text(), filename=name)
    print(f"Verified {len(entries)} file hashes and {verify_splits()} frozen splits.")


if __name__ == "__main__":
    main()

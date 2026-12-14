"""Fetch and verify the pinned source datasets."""
from concurrent.futures import ThreadPoolExecutor

import requests

from spec import INPUT, MATH, MATH_REV, MATH500, MATH500_REV, lock, sha

ASSETS = (
    (MATH, MATH_REV, "data/train-00000-of-00001.parquet", "math_train.parquet", None),
    (MATH, MATH_REV, "data/test-00000-of-00001.parquet", "math_test.parquet", None),
    (MATH500, MATH500_REV, "test.jsonl", "math500.jsonl",
     "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"),
)
ENDPOINTS = ("https://huggingface.co", "https://hf-mirror.com")


def fetch(asset):
    repo, rev, filename, name, expected = asset
    out = INPUT / name
    canonical = repo.replace("DigitalLearningGmbH", "SevenAIGmbH")
    failures = []
    for endpoint in ENDPOINTS:
        try:
            checksum = expected
            if checksum is None:
                api = f"{endpoint}/api/datasets/{canonical}/revision/{rev}?blobs=true"
                meta = requests.get(api, timeout=(8, 25))
                meta.raise_for_status()
                if meta.json()["sha"] != rev:
                    raise ValueError("Dataset revision differs")
                member = next(x for x in meta.json()["siblings"] if x["rfilename"] == filename)
                checksum = member["lfs"]["sha256"]
            if not out.exists():
                url = f"{endpoint}/datasets/{canonical}/resolve/{rev}/{filename}"
                result = requests.get(url, timeout=(8, 60))
                result.raise_for_status()
                tmp = out.with_suffix(".part")
                tmp.write_bytes(result.content)
                if sha(tmp) != checksum:
                    raise ValueError(f"Hash mismatch at {url}")
                tmp.replace(out)
            if sha(out) != checksum:
                raise ValueError(f"Hash mismatch at {out}")
            return name, dict(repo=repo, revision=rev, sha256=checksum, filename=filename)
        except (requests.RequestException, KeyError, ValueError, StopIteration) as exc:
            failures.append(f"{endpoint}: {exc}")
    raise RuntimeError(f"Could not verify {name}: {failures}")


if __name__ == "__main__":
    with ThreadPoolExecutor() as pool:
        result = dict(pool.map(fetch, ASSETS))
    lock(INPUT/"math_sources.json", result)
    print(result, flush=True)

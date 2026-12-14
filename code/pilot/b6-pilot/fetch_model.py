"""Download a pinned Qwen snapshot. Reuse files that pass the repository checksums."""
import argparse
import hashlib
import json
from pathlib import Path

import requests
from huggingface_hub import HfApi

METADATA = {"config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json",
            "special_tokens_map.json", "vocab.json", "merges.txt", "added_tokens.json",
            "model.safetensors.index.json", "chat_template.jinja"}


def matches(path, entry):
    if not path.is_file() or path.stat().st_size != entry.size:
        return False
    hasher = hashlib.sha256() if entry.lfs else hashlib.sha1()
    if not entry.lfs:
        hasher.update(f"blob {entry.size}\0".encode())
    with path.open("rb") as f:
        for block in iter(lambda:f.read(2**20), b""):
            hasher.update(block)
    return hasher.hexdigest() == (entry.lfs.sha256 if entry.lfs else entry.blob_id)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("model"))
    p.add_argument("--tokenizer-only", action="store_true")
    args = p.parse_args()
    m = json.loads((args.data/"manifest.json").read_text())
    api = HfApi()
    info = api.model_info(m["model"], revision=m["revision"], files_metadata=True)
    files = [f for f in info.siblings if f.rfilename in METADATA or
             (not args.tokenizer_only and f.rfilename.endswith(".safetensors") and "/" not in f.rfilename)]
    if not args.tokenizer_only and not any(f.rfilename.endswith(".safetensors") for f in files):
        raise ValueError("No root-level safetensors found")
    args.out.mkdir(parents=True, exist_ok=True)
    for f in files:
        dest = args.out/f.rfilename
        if matches(dest, f):
            continue
        print(f"Downloading {f.rfilename} ({f.size / 2**20:.1f} MiB)", flush=True)
        tmp = dest.with_suffix(dest.suffix+".part")
        url = f"{api.endpoint}/{m['model']}/resolve/{info.sha}/{f.rfilename}"
        with requests.get(url, stream=True, timeout=(20,120)) as response:
            response.raise_for_status()
            with tmp.open("wb") as stream:
                for chunk in response.iter_content(2**20):
                    stream.write(chunk)
        if not matches(tmp, f):
            raise ValueError(f"Checksum mismatch: {dest}")
        tmp.replace(dest)
    print(f"Verified {len(files)} files at revision {info.sha}.")


if __name__ == "__main__":
    main()

#!/usr/bin/env bash
# Rebuild the primary hard-MATH results from the frozen CPU replay inputs.
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: bash replay.sh [output-directory]

The default output is reproduced/ at the root of the release. Set B6_PYTHON
to the Python executable if needed. Python requires NumPy, PyTorch and
Transformers 4.51.3. The calculation uses saved verifier outcomes on CPU.
HELP
}

if [[ ${1:-} == -h || ${1:-} == --help ]]; then
    usage
    exit 0
fi
if (( $# > 1 )); then
    usage >&2
    exit 2
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
root=$script_dir
if [[ ${script_dir##*/} == scripts ]]; then
    root=$(cd -- "$script_dir/.." && pwd -P)
fi
artifacts="$root/artifacts"
report_dir=${1:-"$root/reproduced"}
python=${B6_PYTHON:-python3}

if ! command -v "$python" >/dev/null 2>&1; then
    printf 'Python executable not found: %s\n' "$python" >&2
    exit 1
fi

"$python" - "$artifacts" <<'PY'
import hashlib
import sys
from pathlib import Path

artifacts = Path(sys.argv[1])
checksums = {
    "b6-6h-code.zip": "4d0a1168d973e9dac91de61607508ed393f96a96e48019ac7b4185b23046a8c3",
    "b6-6h-results.tar.gz": "98ca18d8da4791df40780eb97febf01860be6aa60951eb265ba171c8a443b501",
    "b6-final-adapters.tar.gz": "f11af68c8d7cca951921a79fdc4c16d32b0b943daa3645e27ce24a3bb89fa323",
    "b6-hard256-results.tar.gz": "c2d101a6e6d0a87eb3bb2d0eeaea2063173af1f782295c945c7b08b973bbaa9f",
}
for name, expected in checksums.items():
    path = artifacts / name
    if not path.is_file():
        sys.exit(f"Missing archive: {path}")
    with path.open("rb") as source:
        actual = hashlib.sha256()
        for block in iter(lambda: source.read(1024 * 1024), b""):
            actual.update(block)
    if actual.hexdigest() != expected:
        sys.exit(f"SHA-256 mismatch: {path}")
print("Verified the four experiment archives.")

try:
    import numpy
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
except Exception as error:
    sys.exit(f"Could not import the replay dependencies: {error}")
if transformers.__version__ != "4.51.3":
    sys.exit(f"Install Transformers 4.51.3 (found {transformers.__version__}).")
PY

temp_dir=$(mktemp -d "${TMPDIR:-/tmp}/b6-replay.XXXXXXXX")
trap 'rm -rf -- "$temp_dir"' EXIT
mkdir -p -- "$temp_dir/first" "$temp_dir/hard256" "$temp_dir/expected"
"$python" -m zipfile -e "$artifacts/b6-6h-code.zip" "$temp_dir/first"
tar -xzf "$artifacts/b6-6h-results.tar.gz" -C "$temp_dir/first"
tar -xzf "$artifacts/b6-final-adapters.tar.gz" -C "$temp_dir/first"
tar -xzf "$artifacts/b6-hard256-results.tar.gz" -C "$temp_dir/hard256"
ln -s "$temp_dir/first/run/training" "$temp_dir/hard256/run/training"

replayed="$temp_dir/hard256/run/report"
report_files=(independent_256.json combined_320.json coverage.json)
for name in "${report_files[@]}"; do
    mv -- "$replayed/$name" "$temp_dir/expected/$name"
done

"$python" "$temp_dir/hard256/code/replication.py" report "$temp_dir/first"

"$python" - "$temp_dir/expected" "$replayed" <<'PY'
import hashlib
import json
import math
import sys
from pathlib import Path

expected, replayed = map(Path, sys.argv[1:])
report_names = ("independent_256.json", "combined_320.json", "coverage.json")


def compare(old, new, path):
    if type(old) is not type(new):
        raise ValueError(f"Type mismatch at {path}: {old!r} versus {new!r}")
    if isinstance(old, dict):
        if old.keys() != new.keys():
            raise ValueError(f"Keys differ at {path}")
        for key, value in old.items():
            compare(value, new[key], f"{path}.{key}")
    elif isinstance(old, list):
        if len(old) != len(new):
            raise ValueError(f"Lengths differ at {path}")
        for index, (left, right) in enumerate(zip(old, new)):
            compare(left, right, f"{path}[{index}]")
    elif isinstance(old, float):
        if not math.isclose(old, new, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"Values differ at {path}: {old!r} versus {new!r}")
    elif old != new:
        raise ValueError(f"Values differ at {path}: {old!r} versus {new!r}")


if all((expected / name).read_bytes() == (replayed / name).read_bytes() for name in report_names):
    print("All three regenerated JSON files match the archive byte for byte.")
else:
    try:
        for name in report_names:
            old, new = (json.loads((p / name).read_bytes()) for p in (expected, replayed))
            if name == "coverage.json":
                for key, summary in zip(("independent_sha256", "combined_sha256"), report_names):
                    for folder, record in ((expected, old), (replayed, new)):
                        actual = hashlib.sha256((folder / summary).read_bytes()).hexdigest()
                        if record.pop(key) != actual:
                            raise ValueError(f"Summary checksum mismatch in {folder / name}")
            compare(old, new, name)
    except ValueError as error:
        sys.exit(str(error))
    print("Regenerated JSON matches the archive within 1e-12 absolute float tolerance.")
PY

mkdir -p -- "$report_dir"
for name in "${report_files[@]}"; do
    cp -- "$replayed/$name" "$report_dir/$name"
done
printf 'Reports written to %s\n' "$(cd -- "$report_dir" && pwd -P)"

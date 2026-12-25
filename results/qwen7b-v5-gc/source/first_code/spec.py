"""Frozen settings for the B6 confirmatory experiment."""
import hashlib
import json
from pathlib import Path

from core import MODEL, dump

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "inputs"
OUT = ROOT / "run"
BASE_SHA = {
    "model-00001-of-00004.safetensors": "a1333e6293854747c481288ea83b348226af178dd565c49b6f9495ba1966aba7",
    "model-00002-of-00004.safetensors": "f5d25a2772cb825164a2a2c0fb6d51a87e282abf21e4dd75bc5cfb3cd0ea6185",
    "model-00003-of-00004.safetensors": "8efdec4c1bc12317ae1a38dc42b595ce777738a64deea3fcb8a0a91381bcdfd5",
    "model-00004-of-00004.safetensors": "1a72d403cdf0c1ec3cb7f289f17b394a01e64394c2e9b3c0f94dbce3faf879bd"
}
REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
MATH = "DigitalLearningGmbH/MATH-lighteval"
MATH_REV = "0530c78699ea5e8eb5530600900e1f328b48acad"
MATH500 = "HuggingFaceH4/MATH-500"
MATH500_REV = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
SVAMP_REV = "78e727689e1c1bebfc4be39c446898e8e10b0518"
CAPS = (512, 1024, 2048)
CAP = CAPS[-1]
DATA_SEED = 267303
SCREEN_SEED = 784316
EVAL_SEED = 713332
BOOT_SEED = 121015
TRAIN_QUESTIONS = 48
ARMS = {"D":"gated", "E":"fixed"}
SEEDS = (41, 73)
DRAWS = {"hard": 8, "easy": 2, "svamp": 2}
CHECKPOINTS = (96,)
META = dict(model=MODEL, revision=REVISION, weights_sha256=BASE_SHA)
STEPS = 2 * TRAIN_QUESTIONS
SAVE_STEPS = 32


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def lock(path, obj):
    if path.exists():
        if read(path) != json.loads(json.dumps(obj)):
            raise ValueError(f"Frozen inputs differ: {path}")
    else:
        dump(path, obj)


def jobs():
    arms = list(ARMS)
    for offset, seed in enumerate(SEEDS):
        for arm in arms[offset:] + arms[:offset]:
            yield seed, arm

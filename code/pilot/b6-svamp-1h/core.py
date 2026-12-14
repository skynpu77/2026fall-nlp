"""Shared, dependency-free experiment definitions."""
import hashlib
import json
import math
import re
from pathlib import Path

GROUP = 8
MODEL = "Qwen/Qwen2.5-Math-1.5B-Instruct"
PROMPT_CAP = 1024
COMPLETION_CAP = 1024
TEMPERATURE = 0.8
TOP_P = 0.95
ARMS = ("grpo", "dr", "fixed", "gated")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def dump(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read_jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def prompt(question):
    return [
        {"role": "system", "content": r"Solve the math problem step by step. Put only your final answer in \boxed{}."},
        {"role": "user", "content": question},
    ]


def last_box(text):
    starts = list(re.finditer(r"\\(?:boxed|fbox)\s*\{", text))
    if not starts:
        return None
    start = starts[-1].end()
    depth = 1
    for pos in range(start, len(text)):
        char = text[pos]
        if char in "{}" and (pos == start or text[pos - 1] != "\\"):
            depth += 1 if char == "{" else -1
            if depth == 0:
                return text[start:pos].strip() or None
    return None


def shaped(correct, lengths, arm, weight=0.2, scale=128):
    if arm not in ARMS or not math.isfinite(weight) or not 0 <= weight < 1 or scale <= 0:
        raise ValueError("Invalid experiment parameters")
    if len(correct) != len(lengths) or not correct or any(r not in (0, 1) for r in correct):
        raise ValueError("Expected aligned binary correctness and lengths")
    if any(n < 1 for n in lengths):
        raise ValueError("Completion lengths include the generated EOS token")
    if arm in ("grpo", "dr") or not any(correct):
        return list(map(float, correct))
    anchor = min(n for r, n in zip(correct, lengths) if r)
    gate = max(0.0, 2 * sum(correct) / len(correct) - 1) if arm == "gated" else 1.0
    return [r * (1 - weight * gate * min(1.0, max(0, n - anchor) / scale))
            for r, n in zip(correct, lengths)]


def centered(rewards):
    mean = sum(rewards) / len(rewards)
    return [r - mean for r in rewards]

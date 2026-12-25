"""Use a final answer only. Never grade numbers from the reasoning body."""
import re
from functools import lru_cache

from math_verify import LatexExtractionConfig, parse, verify
from core import last_box

NUMBER = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:/\d+)?"


@lru_cache(maxsize=8192)
def parsed(answer):
    return parse(r"$\boxed{" + answer + "}$", extraction_config=[LatexExtractionConfig()],
                 fallback_mode="no_fallback")


def extract(text):
    text = text.strip()
    if not text:
        return None
    if re.search(r"\\(?:boxed|fbox)\s*\{", text):
        return last_box(text)
    last = text.splitlines()[-1].strip()
    match = re.fullmatch(r"(?:(?:final answer|answer)\s*[:=]\s*|####\s*)?\$?(" +
                         NUMBER + r")\$?\.?", last, flags=re.I)
    return match.group(1) if match else None


def grade(text, gold):
    reference = parsed(gold)
    if not reference:
        raise ValueError(f"Unparseable reference answer: {gold!r}")
    answer = extract(text)
    if answer is None:
        return 0, None, "missing"
    candidate = parsed(answer)
    if not candidate:
        return 0, answer, "unparsed"
    return int(bool(verify(reference, candidate))), answer, "parsed"

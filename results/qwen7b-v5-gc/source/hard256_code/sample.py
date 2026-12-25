"""Collect reproducible groups of eight responses. Completed questions survive interruptions."""
import argparse
import json
import time
from pathlib import Path

import torch
from transformers import GenerationConfig, set_seed

from core import COMPLETION_CAP, GROUP, TEMPERATURE, TOP_P, digest, dump
from grading import grade
from runtime import device_info, frozen, load_policy, model_override, rendered


def trimmed(ids, eos):
    try:
        end = ids.index(eos)
    except ValueError:
        return ids, False
    return ids[:end + 1], True


def sample_group(model, tok, row, device, cap):
    text = rendered(tok, row)
    inp = tok(text, return_tensors="pt", add_special_tokens=False, return_token_type_ids=False).to(device)
    config = GenerationConfig(do_sample=True, temperature=TEMPERATURE, top_p=TOP_P, top_k=0,
                              max_new_tokens=cap, num_return_sequences=GROUP, use_cache=True,
                              pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                              bos_token_id=tok.bos_token_id)
    start = time.perf_counter()
    with torch.inference_mode():
        ids = model.generate(**inp, generation_config=config)[:, inp.input_ids.shape[1]:].cpu().tolist()
    generation_seconds = time.perf_counter() - start
    out = []
    for seq in ids:
        seq, ended = trimmed(seq, tok.eos_token_id)
        answer = tok.decode(seq, skip_special_tokens=True)
        correct, extracted, status = grade(answer, row["gold"])
        out.append(dict(text=answer, correct=correct, answer=extracted, status=status,
                        tokens=len(seq), truncated=not ended))
    return dict(**row, samples=out, generation_seconds=generation_seconds)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="runs/base")
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--cap", type=int, default=COMPLETION_CAP)
    p.add_argument("--seed", type=int, default=41)
    args = p.parse_args()
    hw = device_info()
    manifest, rows = frozen(args.data, "pilot")
    if not 0 < args.count <= len(rows) or args.cap <= 0:
        p.error("count outside frozen pilot or nonpositive cap")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    run = dict(model=manifest["model"], revision=manifest["revision"], local_model=model_override(),
               pilot_hash=manifest["hashes"]["pilot"], seed=args.seed, cap=args.cap, group=GROUP,
               temperature=TEMPERATURE, top_p=TOP_P, hardware=hw)
    cfg = out / "config.json"
    if cfg.exists() and json.loads(cfg.read_text()) != run:
        raise ValueError("Run configuration changed; choose a different --out")
    dump(cfg, run)
    tok, model = load_policy(manifest, model_override())
    model.to("cuda").eval()
    groups = out / "groups"
    groups.mkdir(exist_ok=True)
    for idx, row in enumerate(rows[:args.count], 1):
        dest = groups / (row["qid"] + ".json")
        if dest.exists():
            previous = json.loads(dest.read_text())
            if previous["qid"] != row["qid"] or len(previous["samples"]) != GROUP:
                raise ValueError(f"Incomplete group: {dest}")
            continue
        seed = (int(digest([args.seed, row["qid"]])[:8], 16)) % (2**32)
        set_seed(seed)
        result = sample_group(model, tok, row, "cuda", args.cap)
        dump(dest, result)
        print(f"{idx}/{args.count} {row['qid']} correct={sum(s['correct'] for s in result['samples'])}/{GROUP}", flush=True)
    print(f"Saved {args.count} groups to {groups}")


if __name__ == "__main__":
    main()

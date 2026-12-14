import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from core import PROMPT_CAP, digest, prompt, read_jsonl


def frozen(root, split):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    rows = read_jsonl(root / f"{split}.jsonl")
    if digest(rows) != manifest["hashes"][split] or len({r["qid"] for r in rows}) != len(rows):
        raise ValueError("Split differs from its frozen manifest or contains duplicate IDs")
    return manifest, rows


def device_info():
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one CUDA GPU, e.g. CUDA_VISIBLE_DEVICES=0")
    p = torch.cuda.get_device_properties(0)
    return {"gpu": p.name, "gpu_gib": round(p.total_memory / 2**30, 2),
            "torch": str(torch.__version__), "cuda": torch.version.cuda}


def load_policy(manifest, local_model=None):
    model = local_model or manifest["model"]
    kw = {} if local_model else {"revision": manifest["revision"]}
    tok = AutoTokenizer.from_pretrained(model, **kw)
    if tok.eos_token_id is None:
        raise ValueError("Tokenizer needs EOS")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    policy = AutoModelForCausalLM.from_pretrained(model, torch_dtype=dtype, attn_implementation="sdpa", **kw)
    return tok, policy


def rendered(tok, row):
    text = tok.apply_chat_template(prompt(row["question"]), tokenize=False, add_generation_prompt=True)
    if len(tok(text, add_special_tokens=False)["input_ids"]) > PROMPT_CAP:
        raise ValueError(f"Prompt exceeds {PROMPT_CAP} tokens: {row['qid']}. Increase the shared prompt cap before comparison.")
    return text


def model_override():
    path = os.environ.get("B6_LOCAL_MODEL")
    return str(Path(path).resolve()) if path else None

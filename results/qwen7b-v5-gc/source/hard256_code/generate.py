"""Common seeded decode, resumable rollout shards, and frozen E calibration."""
import argparse
import gzip
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from core import GROUP, TEMPERATURE, TOP_P, digest, dump, shaped, write_jsonl
from spec import (CAP, CAPS, DRAWS, EVAL_SEED, INPUT, META, OUT, SCREEN_SEED, STEPS, TRAIN_QUESTIONS,
                  jobs, lock, read, sha)

CHUNK = 8
EVAL_CHUNK = 8
WORKERS = 10
TOKENIZER = None


def init_score(model_path):
    global TOKENIZER
    from transformers import AutoTokenizer
    TOKENIZER = AutoTokenizer.from_pretrained(model_path, local_files_only=True)


def score(item):
    from grading import grade
    seq, ended, reference, caps = item
    data = {}
    prior = {}
    for cap in caps:
        n = min(len(seq), cap)
        if n not in prior:
            text = TOKENIZER.decode(seq[:n], skip_special_tokens=True)
            correct, answer, status = grade(text, reference)
            prior[n] = (correct, answer, status, text)
        correct, answer, status, text = prior[n]
        data[str(cap)] = dict(correct=correct, answer=answer, status=status, tokens=n,
                              truncated=not (ended and len(seq) <= cap))
    return dict(tokens_ids=seq, text=text, metrics=data)


def seed_for(seed, row, draw):
    return int(digest([seed, row["qid"], draw])[:8], 16)


def pack(path, result):
    temp = path.with_suffix(".partial")
    with gzip.open(temp, "wt", encoding="utf-8", compresslevel=3) as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, separators=(",",":"))
    temp.replace(path)


def load_shard(path, rows, draws, cap=CAP):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        result = json.load(stream)
    groups = result["groups"]
    assert [r["qid"] for r in groups] == [r["qid"] for r in rows]
    for row in groups:
        assert len(row["samples"]) == draws
        for sample in row["samples"]:
            ids = sample["tokens_ids"]
            full = sample["metrics"][str(cap)]
            assert 0 < full["tokens"] == len(ids) <= cap
            assert full["correct"] in (0,1)
            assert not full["truncated"] or len(ids) == cap
    return result


class Engine:
    def __init__(self, model, adapter=False):
        import vllm
        from transformers import AutoTokenizer

        self.model = model
        self.backend = vllm.__version__
        self.tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
        self.llm = vllm.LLM(
            model=model, tokenizer=model, dtype="bfloat16", seed=0,
            max_model_len=4096, gpu_memory_utilization=.83,
            generation_config="vllm", max_num_seqs=256,
            enable_prefix_caching=True, enable_lora=adapter, max_lora_rank=16,
            disable_log_stats=True)
        self.process = ProcessPoolExecutor(
            max_workers=WORKERS, mp_context=multiprocessing.get_context("spawn"),
            initializer=init_score, initargs=(model,))

    def raw(self, rows, draws, seed, cap, adapter=None, greedy=False):
        from core import prompt
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        tokens = [self.tok.apply_chat_template(prompt(row["question"]), tokenize=True,
                   add_generation_prompt=True) for row in rows]
        assert all(len(t) <= 1024 for t in tokens)
        params = [SamplingParams(
            n=1, temperature=0.0 if greedy else TEMPERATURE, top_p=TOP_P, top_k=-1,
            max_tokens=cap, seed=seed_for(seed,row,d), detokenize=False,
            stop_token_ids=[self.tok.eos_token_id])
            for row in rows for d in range(draws)]
        start = time.perf_counter()
        requests = [TokensPrompt(prompt_token_ids=sequence) for sequence in tokens for _ in range(draws)]
        results = self.llm.generate(requests, params, use_tqdm=False, lora_request=adapter)
        assert len(results) == len(requests)
        outputs = []
        for result, request in zip(results, requests, strict=True):
            assert result.prompt_token_ids == request["prompt_token_ids"]
            (sample,) = result.outputs
            seq = list(sample.token_ids)
            ended = sample.finish_reason == "stop" or bool(seq and seq[-1] == self.tok.eos_token_id)
            if ended and (not seq or seq[-1] != self.tok.eos_token_id):
                assert len(seq) < cap
                seq.append(self.tok.eos_token_id)
            assert len(seq) == cap or ended
            assert seq and (self.tok.eos_token_id not in seq[:-1])
            assert ended == (seq[-1] == self.tok.eos_token_id)
            outputs.append((seq, ended))
        return outputs, time.perf_counter() - start

    def generate(self, rows, draws, seed, caps, adapter):
        raw, elapsed = self.raw(rows, draws, seed, max(caps), adapter)
        inputs = [(ids, ended, rows[idx//draws]["gold"], caps)
                  for idx, (ids, ended) in enumerate(raw)]
        scored = list(self.process.map(score, inputs, chunksize=4))
        groups = [dict(**row, samples=scored[i*draws:(i+1)*draws]) for i, row in enumerate(rows)]
        return dict(seconds=elapsed, groups=groups)

    def close(self):
        self.process.shutdown()


class ScreeningEngine:
    """Use the Transformers sampler for screening or paired adapter evaluation."""
    def __init__(self, model, checkpoint=None):
        from runtime import load_policy

        self.tok, self.policy = load_policy(META, model)
        if checkpoint is not None:
            from peft import PeftModel
            self.policy = PeftModel.from_pretrained(self.policy, str(checkpoint), is_trainable=False)
        self.policy.to("cuda").eval()
        self.process = ProcessPoolExecutor(
            max_workers=WORKERS, mp_context=multiprocessing.get_context("spawn"),
            initializer=init_score, initargs=(model,))

    def generate(self, rows, draws, seed, caps, adapter):
        import torch
        from transformers import GenerationConfig, set_seed
        from runtime import rendered
        from sample import trimmed

        prompts = [rendered(self.tok, row) for row in rows]
        inp = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False,
                       return_token_type_ids=False).to("cuda")
        config = GenerationConfig(max_new_tokens=max(caps), num_return_sequences=draws,
                                  do_sample=True, temperature=TEMPERATURE, top_p=TOP_P, top_k=0,
                                  pad_token_id=self.tok.pad_token_id, eos_token_id=self.tok.eos_token_id,
                                  bos_token_id=self.tok.bos_token_id, use_cache=True)
        set_seed(int(digest([seed,[r["qid"] for r in rows]])[:8],16))
        start = time.perf_counter()
        with torch.inference_mode():
            output = self.policy.generate(**inp, generation_config=config)
            sequences = output[:,inp.input_ids.shape[1]:].tolist()
        elapsed = time.perf_counter()-start
        assert len(sequences) == len(rows)*draws
        inputs = []
        for i, seq in enumerate(sequences):
            ids, ended = trimmed(seq, self.tok.eos_token_id)
            inputs.append((ids, ended, rows[i//draws]["gold"], caps))
        scored = list(self.process.map(score, inputs, chunksize=4))
        groups = [dict(**row, samples=scored[i*draws:(i+1)*draws]) for i, row in enumerate(rows)]
        return dict(seconds=elapsed, groups=groups)

    def close(self):
        self.process.shutdown()


def inspect_engine(model):
    from core import prompt, read_jsonl
    from spec import INPUT
    from transformers import GenerationConfig
    from runtime import load_policy

    import torch

    rows = read_jsonl(INPUT/"dev.jsonl")[:4]
    tok, hf = load_policy(META, model)
    hf.to("cuda").eval()
    prompts = [tok.apply_chat_template(prompt(r["question"]), tokenize=False,
                                       add_generation_prompt=True) for r in rows]
    inp = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    config = GenerationConfig(max_new_tokens=32, do_sample=False, pad_token_id=tok.pad_token_id,
                              eos_token_id=tok.eos_token_id, bos_token_id=tok.bos_token_id)
    with torch.inference_mode():
        reference = hf.generate(**inp, generation_config=config)[:,inp.input_ids.shape[1]:].tolist()
    del hf, inp
    torch.cuda.empty_cache()
    engine = Engine(model, adapter=True)
    try:
        raw, _ = engine.raw(rows, 1, 562, 32, greedy=True)
        lengths = []
        for (tokens, _), gold in zip(raw, reference, strict=True):
            identical = 0
            for left, right in zip(tokens, gold):
                if left != right:
                    break
                identical += 1
            lengths.append(identical)
        if sum(n >= 16 for n in lengths) < 3:
            raise ValueError(f"Unexpected greedy backend discrepancy: {lengths}")
        raw, _ = engine.raw(rows, 2, EVAL_SEED, 64)
        repeat, _ = engine.raw(rows, 2, EVAL_SEED, 64)
        assert raw == repeat
        result = engine.generate(rows, 2, EVAL_SEED, (16,32,64), None)
        assert len(result["groups"]) == 4
        lock(OUT/"engine_check.json", dict(backend=f"vllm:{engine.backend}", greedy_common_prefix=lengths,
                                          seeded_replay=True, scored_prefixes=[16,32,64]))
        print(f"Backend check passed. Greedy common prefixes (tokens): {lengths}", flush=True)
    finally:
        engine.close()


def calibrate(model):
    import transformers
    from runtime import frozen

    prior, rows = frozen(INPUT/"pilot48","pilot")
    assert len(rows) == TRAIN_QUESTIONS
    folder = OUT/"calibration"
    folder.mkdir(parents=True, exist_ok=True)
    train = OUT/"train_data"
    train.mkdir(exist_ok=True)
    lock(folder/"config.json", dict(**META, hash=digest(rows), backend="transformers:"+transformers.__version__,
         seed=SCREEN_SEED, temperature=TEMPERATURE, top_p=TOP_P, cap=CAP,
         batch=CHUNK, draws=2*GROUP, calibration_groups=[[0,GROUP],[GROUP,2*GROUP]]))
    if (train/"manifest.json").exists():
        _, frozen_rows = frozen(train, "train")
        assert frozen_rows == rows
        return
    fixed_deduction = gated_deduction = 0.
    engine = None
    try:
        for offset in range(0,len(rows),CHUNK):
            batch = rows[offset:offset+CHUNK]
            shard = folder/f"{offset//CHUNK:05d}.json.gz"
            if not shard.exists():
                engine = engine or ScreeningEngine(model)
                pack(shard, engine.generate(batch,2*GROUP,SCREEN_SEED,(CAP,),None))
            data = load_shard(shard,batch,2*GROUP)
            for row in data["groups"]:
                for start in (0,GROUP):
                    metrics = [r["metrics"][str(CAP)] for r in row["samples"][start:start+GROUP]]
                    hits = [m["correct"] for m in metrics]
                    lengths = [m["tokens"] for m in metrics]
                    fixed_deduction += sum(c-r for c,r in zip(hits,shaped(hits,lengths,"fixed",.2)))
                    gated_deduction += sum(c-r for c,r in zip(hits,shaped(hits,lengths,"gated",.2)))
            print(f"Calibration {offset+len(batch)}/{len(rows)} prompts",flush=True)
        assert fixed_deduction > 0.
        weight = .2*gated_deduction/fixed_deduction
        assert 0. <= weight <= .2+1e-12
        write_jsonl(train/"train.jsonl",rows)
        lock(train/"manifest.json",dict(**META, hashes={"train":digest(rows)}, questions=len(rows),
             parent_pilot_hash=prior["hashes"]["pilot"], raw_fixed_lambda_02=fixed_deduction,
             raw_gated_lambda_02=gated_deduction, lambda_E=weight,
             calibration_config_sha256=sha(folder/"config.json")))
        print(f"Calibrated E coefficient: {weight:.8f}",flush=True)
    finally:
        if engine:
            engine.close()


def check_hf(model):
    import transformers
    from runtime import frozen

    _, rows = frozen(OUT/"data","dev")
    engine = ScreeningEngine(model, OUT/"inference_smoke_adapter")
    try:
        pair = [engine.generate(rows[:2],2,EVAL_SEED,(32,64),None) for _ in range(2)]
        assert pair[0]["groups"] == pair[1]["groups"]
        lock(OUT/"engine_check.json", dict(backend=f"transformers:{transformers.__version__}",
                                          seeded_replay=True, scored_prefixes=[32,64],
                                          adapter_load=True))
    finally:
        engine.close()


def evaluation_rows(split):
    from runtime import frozen

    rows = frozen(OUT/"data", split)[1]
    return rows


def evaluate(model):
    backend = read(OUT/"engine_check.json")["backend"]
    use_vllm = backend.startswith("vllm:")
    if use_vllm:
        from vllm.lora.request import LoRARequest
    predictions = OUT/"evaluation"
    predictions.mkdir(parents=True, exist_ok=True)
    suites = {name:evaluation_rows(name) for name in DRAWS}
    hardware_job_count = len(tuple(jobs()))
    joint_engine = None
    try:
        for index, (seed,arm) in enumerate(jobs(),1):
            checkpoint = OUT/"training"/f"s{seed}"/arm/"adapter"
            expected = read(checkpoint.parent/"summary.json")["adapter_sha256"]
            adapter_sha = sha(checkpoint/"adapter_model.safetensors")
            assert adapter_sha == expected
            adapter = LoRARequest(f"{seed}-{arm}",index,str(checkpoint)) if use_vllm else None
            engine = None
            try:
                for split, rows in suites.items():
                    path = predictions/f"s{seed}"/arm/split
                    path.mkdir(parents=True, exist_ok=True)
                    lock(path/"config.json", dict(**META, arm=arm, seed=seed, step=STEPS,
                         adapter=adapter_sha, data_hash=digest(rows), draws=DRAWS[split], caps=list(CAPS),
                         generation_seed=EVAL_SEED, temperature=TEMPERATURE, top_p=TOP_P,
                         backend=backend, chunk=EVAL_CHUNK))
                    for offset in range(0,len(rows),EVAL_CHUNK):
                        batch = rows[offset:offset+EVAL_CHUNK]
                        shard = path/f"{offset//EVAL_CHUNK:05d}.json.gz"
                        if not shard.exists():
                            if use_vllm and joint_engine is None:
                                joint_engine = Engine(model, adapter=True)
                            if engine is None:
                                engine = joint_engine if use_vllm else ScreeningEngine(model,checkpoint)
                            pack(shard, engine.generate(batch,DRAWS[split],EVAL_SEED,CAPS,adapter))
                        data = load_shard(shard,batch,DRAWS[split])
                        print(f"Eval {index}/{hardware_job_count} s{seed} {arm} {split}: "
                              f"{offset+len(batch)}/{len(rows)} ({data['seconds']:.1f}s)",flush=True)
                    lock(path/"complete.json", dict(questions=len(rows), draws=DRAWS[split],
                         shards=(len(rows)+EVAL_CHUNK-1)//EVAL_CHUNK))
            finally:
                if engine and not use_vllm:
                    engine.close()
                    del engine
                    import torch
                    torch.cuda.empty_cache()
    finally:
        if joint_engine:
            joint_engine.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check","check-hf","calibrate","evaluate"))
    args = parser.parse_args()
    model = os.environ["B6_LOCAL_MODEL"]
    {"check":inspect_engine,"check-hf":check_hf,"calibrate":calibrate,"evaluate":evaluate}[args.stage](model)

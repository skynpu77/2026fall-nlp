"""Single-GPU formal TRL training with atomic rollout records and paired-step checkpoints."""
import argparse
import math
import os
import shutil
import time
from pathlib import Path

import torch

# Deterministic CUDA cumsum compatibility
_original_cumsum = torch.Tensor.cumsum

def _deterministic_cumsum(self, *args, **kwargs):
    if self.is_cuda and torch.are_deterministic_algorithms_enabled():
        return _original_cumsum(
            self.cpu(), *args, **kwargs
        ).to(self.device)
    return _original_cumsum(self, *args, **kwargs)

torch.Tensor.cumsum = _deterministic_cumsum

# NumPy RNG checkpoint compatibility
import numpy as np

torch.serialization.add_safe_globals([
    np.core.multiarray._reconstruct,
    np.ndarray,
    np.dtype,
    type(np.dtype(np.uint32)),
])
from datasets import Dataset
from peft import LoraConfig
from safetensors.torch import load_file
from transformers import TrainerCallback, set_seed
from trl import GRPOConfig, GRPOTrainer

from core import GROUP, PROMPT_CAP, TEMPERATURE, TOP_P, digest, dump, shaped
from grading import grade
from runtime import device_info, frozen, load_policy, model_override, rendered
from spec import ARMS, CAP, CHECKPOINTS, META, OUT, SAVE_STEPS, SEEDS, STEPS, lock, read, sha


class Monitor(TrainerCallback):
    def __init__(self, trainer, dest, interval, pause):
        self.trainer = trainer
        self.dest = dest
        self.interval = interval
        self.pause = pause
        self.start = time.monotonic()
        self.last_step = self.start

    def on_step_end(self, args, state, control, **kwargs):
        now = time.monotonic()
        step = state.global_step
        counters = self.trainer.telemetry
        dump(self.dest/"steps"/f"{step:04d}.json", dict(
            step=step, step_seconds=now-self.last_step,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(), **counters))
        self.last_step = now
        self.trainer.telemetry = self.trainer.empty_telemetry()
        if self.pause == step:
            control.should_save = True
            control.should_training_stop = True
        return control

    def on_save(self, args, state, control, **kwargs):
        step = state.global_step
        if step % 2:
            raise ValueError("Checkpoint splits a cached pair of updates")
        checkpoint = self.dest/f"checkpoint-{step}"
        for name in ("adapter_model.safetensors", "trainer_state.json", "optimizer.pt",
                     "scheduler.pt", "rng_state.pth"):
            if not (checkpoint/name).is_file() or not (checkpoint/name).stat().st_size:
                raise ValueError(f"Missing or empty checkpoint member: {checkpoint/name}")
        lock(checkpoint/"complete.json", dict(step=step, adapter_sha256=sha(checkpoint/"adapter_model.safetensors")))
        # Keep the latest usable checkpoint plus the protocol milestones.
        for old in self.dest.glob("checkpoint-*"):
            old_step = int(old.name.rsplit("-",1)[1])
            if old_step < step and old_step not in CHECKPOINTS:
                shutil.rmtree(old)
        return control


class Auditor(GRPOTrainer):
    @staticmethod
    def empty_telemetry():
        return dict(entropy_nats_sum=0.0, valid_tokens=0, clipped_tokens=0)

    def __init__(self, *args, dest, eos, arm, weight, metrics, **kwargs):
        self.dest = dest
        self.eos = eos
        self.arm = arm
        self.weight = weight
        self.metrics = metrics
        self.capture = False
        self.telemetry = self.empty_telemetry()
        super().__init__(*args, reward_funcs=self.reward, **kwargs)

    def reward(self, completions, completion_ids, qid, gold, **kwargs):
        if not (len(completions) == len(completion_ids) == len(qid) == len(gold) == GROUP
                and len(set(qid)) == len(set(gold)) == 1):
            raise ValueError("Incomplete or mixed generation group")
        start_step = self.state.global_step
        if start_step % 2:
            raise ValueError(f"Rollout generated in the middle of a cached pair at step {start_step}")
        graded = [grade(text,gold[0]) for text in completions]
        correct = [r[0] for r in graded]
        lengths = [len(ids) for ids in completion_ids]
        rewards = shaped(correct, lengths, self.arm, self.weight)
        row = dict(group=start_step//2, qid=qid[0], correct=correct, tokens=lengths, rewards=rewards,
                   pass_rate=sum(correct)/GROUP, gate=max(0, 2*sum(correct)/GROUP-1),
                   penalty=[r-score for r,score in zip(correct,rewards)],
                   truncated=[seq[-1] != self.eos for seq in completion_ids],
                   parse_status=[r[2] for r in graded], token_ids_hash=digest(completion_ids))
        # The same step's file is overwritten if a previous uncommitted portion is replayed.
        dump(self.dest/"rollouts"/f"{start_step//2:04d}.json", row)
        return rewards

    def _get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep, batch_size=None):
        result = super()._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep, batch_size)
        if self.capture:
            self.captured_logps = result.detach()
        return result

    def _compute_loss(self, model, inputs):
        if not self.metrics:
            return super()._compute_loss(model, inputs)
        valid = inputs["completion_mask"].bool()

        @torch.no_grad()
        def entropy_hook(module, args, output):
            logits = output.logits[:, :-1, :][:, -valid.shape[-1]:, :]
            # Metrics read the raw logits before the trainer applies sampling temperature.
            nats = torch.zeros((), device=logits.device, dtype=torch.float32)
            for row, mask in zip(logits, valid, strict=True):
                length = int(mask.sum())
                for chunk in row[:length].split(32):
                    logp = torch.log_softmax(chunk.float(), dim=-1)
                    nats -= (logp.exp() * logp).sum()
            self.telemetry["entropy_nats_sum"] += nats.item()

        hook = model.register_forward_hook(entropy_hook)
        self.capture = True
        try:
            loss = super()._compute_loss(model, inputs)
        finally:
            self.capture = False
            hook.remove()
        with torch.no_grad():
            previous = inputs["old_per_token_logps"]
            ratios = torch.exp(self.captured_logps - previous)
            advantage = inputs["advantages"].unsqueeze(-1)
            clipped = ((ratios < 1-self.epsilon_low) & (advantage < 0)) | (
                       (ratios > 1+self.epsilon_high) & (advantage > 0))
            self.telemetry["clipped_tokens"] += int((clipped & valid).sum())
            self.telemetry["valid_tokens"] += int(valid.sum())
        del self.captured_logps
        return loss


def usable_checkpoint(dest):
    items = sorted(dest.glob("checkpoint-*"), key=lambda p:int(p.name.rsplit("-",1)[1]))
    for path in reversed(items):
        if (path/"complete.json").exists():
            info = read(path/"complete.json")
            if info["adapter_sha256"] != sha(path/"adapter_model.safetensors"):
                raise ValueError(f"Committed checkpoint hash differs: {path}")
            return str(path)
        shutil.rmtree(path)
    return None


def coverage(dest, rows, steps):
    rollouts = [read(dest/"rollouts"/f"{i:04d}.json") for i in range(steps//2)]
    assert len({r["qid"] for r in rollouts}) == len(rollouts)
    assert {r["qid"] for r in rollouts} <= {r["qid"] for r in rows}
    assert len(list((dest/"rollouts").glob("*.json"))) == steps//2
    telemetry = [read(dest/"steps"/f"{i:04d}.json") for i in range(1,steps+1)]
    return rollouts, telemetry


def run(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    if args.smoke:
        _, rows = frozen(OUT/"data", "dev")
        rows = rows[:8]
        steps, cap, interval = 6, 256, 2
        weight = .1
        dest = OUT/"smoke"/args.smoke
    else:
        manifest, rows = frozen(OUT/"train_data", "train")
        steps, cap, interval = STEPS, CAP, SAVE_STEPS
        weight = manifest["lambda_E"] if args.arm == "E" else .2
        dest = OUT/"training"/f"s{args.seed}"/args.arm
        assert len(rows)*2 == STEPS and args.metrics and args.pause is None
    arm = ARMS[args.arm]
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("steps","rollouts","attempts"):
        (dest/name).mkdir(exist_ok=True)
    hw = device_info()
    lock(dest/"config.json", dict(**META, arm=args.arm, reward=arm, lambda_value=weight, scale=128,
         seed=args.seed, cap=cap, steps=steps, group=GROUP, learning_rate=1e-5,
         temperature=TEMPERATURE, top_p=TOP_P, epsilon=.2, beta=0., lora_rank=16,
         lora_alpha=32, optimizer="adamw_torch", save_interval=interval,
         iterations=2, microbatch=1, manifest_hash=digest(rows), telemetry=args.metrics,
         deterministic_cuda=True, hardware=hw))
    if (dest/"summary.json").exists():
        assert read(dest/"summary.json")["adapter_sha256"] == sha(dest/"adapter"/"adapter_model.safetensors")
        return
    ckpt = usable_checkpoint(dest)
    if ckpt and read(Path(ckpt)/"complete.json")["step"] == steps:
        finish(dest, rows, steps, args.metrics, ckpt)
        return
    set_seed(args.seed)
    tok, base = load_policy(META, model_override())
    dataset = Dataset.from_list([dict(qid=r["qid"], gold=r["gold"], prompt=rendered(tok,r)) for r in rows])
    bf16 = torch.cuda.is_bf16_supported()
    cfg = GRPOConfig(output_dir=str(dest), seed=args.seed, data_seed=args.seed, max_steps=steps,
        per_device_train_batch_size=1, gradient_accumulation_steps=GROUP, generation_batch_size=GROUP,
        num_generations=GROUP, num_iterations=2, max_prompt_length=PROMPT_CAP, max_completion_length=cap,
        temperature=TEMPERATURE, top_p=TOP_P, top_k=0, beta=0.0, epsilon=.2, epsilon_high=.2,
        loss_type="grpo" if arm=="grpo" else "dr_grpo", scale_rewards=arm=="grpo",
        learning_rate=1e-5, lr_scheduler_type="constant", warmup_steps=0, weight_decay=0.0,
        optim="adamw_torch", max_grad_norm=1.0, bf16=bf16, fp16=not bf16, use_vllm=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, disable_dropout=True, remove_unused_columns=False,
        mask_truncated_completions=False, save_strategy="steps", save_steps=interval,
        eval_strategy="no", report_to="none", logging_steps=1, dataloader_num_workers=0,
        logging_nan_inf_filter=False, disable_tqdm=True)
    lora = LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.0,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], bias="none")
    trainer = Auditor(model=base, args=cfg, processing_class=tok, train_dataset=dataset,
                      peft_config=lora, dest=dest, eos=tok.eos_token_id, metrics=args.metrics,
                      arm=arm, weight=weight)
    if not (dest/"initial"/"adapter_model.safetensors").exists():
        trainer.model.save_pretrained(str(dest/"initial"))
    trainer.add_callback(Monitor(trainer, dest, interval, args.pause))
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    result = None
    attempt = dest/"attempts"/f"{time.time_ns()}.json"
    dump(attempt, dict(start_unix=time.time(), checkpoint=ckpt, ended=False))
    try:
        result = trainer.train(resume_from_checkpoint=ckpt)
        torch.cuda.synchronize()
    finally:
        dump(attempt, dict(start_unix=read(attempt)["start_unix"], elapsed_seconds=time.monotonic()-start,
                           checkpoint=ckpt, ended=True, success=result is not None,
                           last_step=trainer.state.global_step,
                           peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                           peak_reserved_bytes=torch.cuda.max_memory_reserved()))
    if result is None or not math.isfinite(result.training_loss):
        raise RuntimeError("Training loss is not finite")
    if args.pause and trainer.state.global_step == args.pause:
        return
    if trainer.state.global_step != steps:
        raise ValueError(f"Expected {steps} updates, got {trainer.state.global_step}")
    finish(dest, rows, steps, args.metrics, str(dest/f"checkpoint-{steps}"))


def finish(dest, rows, steps, metrics, completed):
    completed = Path(completed)
    assert read(completed/"complete.json")["step"] == steps
    rollouts, telemetry = coverage(dest, rows, steps)
    history = read(completed/"trainer_state.json")["log_history"]
    for item in history:
        if any(isinstance(v,float) and not math.isfinite(v) for v in item.values()):
            raise ValueError(f"Nonfinite step metrics: {item}")
    adapter = dest/"adapter"
    adapter.mkdir(exist_ok=True)
    for name in ("adapter_config.json","adapter_model.safetensors"):
        temp = adapter/(name+".tmp")
        shutil.copyfile(completed/name, temp)
        temp.replace(adapter/name)
    initial = load_file(str(dest/"initial"/"adapter_model.safetensors"))
    final = load_file(str(adapter/"adapter_model.safetensors"))
    assert set(initial) == set(final)
    change = math.sqrt(sum((final[k].float()-v.float()).square().sum().item() for k,v in initial.items()))
    assert math.isfinite(change)
    if steps==STEPS:
        assert change > 0
    valid = sum(r["valid_tokens"] for r in telemetry)
    assert not metrics or valid == 2*sum(sum(r["tokens"]) for r in rollouts) > 0
    group_samples = [(y,n,c) for r in rollouts for y,n,c in zip(r["correct"],r["tokens"],r["truncated"])]
    by_correct = {}
    for label in (0,1):
        subset = [(n,c) for y,n,c in group_samples if y==label]
        by_correct[label] = dict(samples=len(subset), mean_tokens=sum(n for n,_ in subset)/len(subset) if subset else None,
                                 truncated=sum(c for _,c in subset))
    dump(dest/"history.json",history)
    summary = dict(steps=steps, rollout_groups=len(rollouts), qid_order=[r["qid"] for r in rollouts],
         adapter_sha256=sha(adapter/"adapter_model.safetensors"), adapter_update_l2=change,
         rollouts_by_correct=by_correct, generated_tokens=sum(n for _,n,_ in group_samples),
         gate_nonzero=sum(r["gate"]>0 for r in rollouts), mean_pass_rate=sum(r["pass_rate"] for r in rollouts)/len(rollouts),
         penalty_total=sum(sum(r["penalty"]) for r in rollouts),
         penalty_nonzero_samples=sum(x>0 for r in rollouts for x in r["penalty"]),
         entropy_nats=sum(r["entropy_nats_sum"] for r in telemetry)/valid if valid else None,
         policy_clip_ratio=sum(r["clipped_tokens"] for r in telemetry)/valid if valid else None,
         committed_steps_seconds=sum(r["step_seconds"] for r in telemetry),
         training_attempts=[read(p) for p in sorted((dest/"attempts").glob("*.json"))])
    dump(dest/"summary.json",summary)
    print({k:v for k,v in summary.items() if k!="qid_order"},flush=True)


def check():
    from safetensors.torch import load_file
    destinations = [OUT/"smoke"/name for name in ("reference", "uninterrupted", "resumed")]
    histories = [[read(p) for p in sorted((d/"rollouts").glob("*.json"))] for d in destinations]
    assert histories[0]==histories[1]==histories[2] and len(histories[0])==3
    files = [load_file(str(d/"adapter"/"adapter_model.safetensors")) for d in destinations]
    error = max((f[k]-files[0][k]).abs().max().item() for f in files[1:] for k in f)
    assert error <= 1e-7, error
    assert read(destinations[1]/"summary.json")["entropy_nats"] > 0
    assert len(read(destinations[2]/"summary.json")["training_attempts"]) == 2
    lock(OUT/"training_check.json", dict(identical_rollouts=True, max_tensor_abs_diff=error,
                                        resumed_from_step=2, compared_final_step=6))
    print("Training telemetry and resumed training match the uninterrupted reference.",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, default="D")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=41)
    parser.add_argument("--smoke", choices=("reference","uninterrupted","resumed"))
    parser.add_argument("--pause", type=int, choices=(2,))
    parser.add_argument("--metrics", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--check", action="store_true")
    arguments=parser.parse_args()
    check() if arguments.check else run(arguments)

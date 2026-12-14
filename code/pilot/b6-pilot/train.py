"""Single-GPU LoRA smoke training. Rewards are centered by TRL only once."""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import set_seed
from trl import GRPOConfig, GRPOTrainer

from core import ARMS, COMPLETION_CAP, GROUP, PROMPT_CAP, TEMPERATURE, TOP_P, dump, shaped
from grading import grade
from runtime import device_info, frozen, load_policy, model_override, rendered


def make_reward(arm, weight, scale, log, eos_id):
    def reward(completions, completion_ids, qid, gold, **kwargs):
        if len(completions) % GROUP or len({len(completions),len(completion_ids),len(qid),len(gold)}) != 1:
            raise ValueError("Incomplete generation group")
        rewards = []
        records = []
        for i in range(0, len(qid), GROUP):
            sl = slice(i, i + GROUP)
            if len(set(qid[sl])) != 1 or len(set(gold[sl])) != 1:
                raise ValueError("Sampler mixed different questions in a group")
            labels = [grade(text, gold[i]) for text in completions[sl]]
            correct = [x[0] for x in labels]
            lengths = [len(ids) for ids in completion_ids[sl]]
            scores = shaped(correct, lengths, arm, weight, scale)
            records.append(dict(qid=qid[i], correct=correct, tokens=lengths, rewards=scores,
                                truncated=[ids[-1] != eos_id for ids in completion_ids[sl]],
                                parse_status=[x[2] for x in labels]))
            rewards.extend(scores)
        with log.open("a") as f:
            for record in records:
                f.write(json.dumps(record) + "\n")
        return rewards
    return reward


def build_trainer(policy, tok, dataset, arm, out, steps, cap, micro, seed, weight, scale, cpu=False):
    bf16 = not cpu and torch.cuda.is_bf16_supported()
    args = GRPOConfig(output_dir=str(out), seed=seed, data_seed=seed, max_steps=steps,
        per_device_train_batch_size=micro, gradient_accumulation_steps=GROUP // micro,
        generation_batch_size=GROUP, num_generations=GROUP, num_iterations=2,
        max_prompt_length=PROMPT_CAP, max_completion_length=cap, temperature=TEMPERATURE,
        top_p=TOP_P, top_k=0, beta=0.0, epsilon=.2, epsilon_high=.2,
        loss_type="grpo" if arm == "grpo" else "dr_grpo", scale_rewards=arm == "grpo",
        learning_rate=1e-5, lr_scheduler_type="constant", warmup_steps=0, weight_decay=0.0,
        optim="adamw_torch", max_grad_norm=1.0, bf16=bf16, fp16=(not cpu and not bf16),
        use_cpu=cpu, use_vllm=False, gradient_checkpointing=False, disable_dropout=True,
        remove_unused_columns=False, mask_truncated_completions=False, save_strategy="no",
        eval_strategy="no", report_to="none", logging_steps=1, dataloader_num_workers=0)
    lora = LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.0,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], bias="none")
    return GRPOTrainer(model=policy, args=args, processing_class=tok, train_dataset=dataset,
        reward_funcs=make_reward(arm, weight, scale, out/"reward_groups.jsonl", tok.eos_token_id),
        peft_config=lora)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--data", default="data")
    p.add_argument("--split", choices=["pilot","train"], default="pilot")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--cap", type=int, default=COMPLETION_CAP)
    p.add_argument("--micro", type=int, choices=[1,2,4,8], default=1)
    p.add_argument("--weight", type=float, default=.2)
    p.add_argument("--scale", type=int, default=128)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.steps < 1 or a.cap < 1:
        p.error("steps and cap must be positive")
    shaped([1], [1], a.arm, a.weight, a.scale)
    out = a.out or Path(f"runs/{a.arm}-{a.seed}")
    if out.exists() and any(out.iterdir()):
        p.error(f"{out} contains an earlier run; specify a new --out.")
    hw = device_info()
    manifest, rows = frozen(a.data, a.split)
    set_seed(a.seed)
    tok, policy = load_policy(manifest, model_override())
    ds = Dataset.from_list([dict(qid=r["qid"], gold=r["gold"], prompt=rendered(tok,r)) for r in rows])
    out.mkdir(parents=True, exist_ok=True)
    dump(out/"run.json", {**vars(a), "out":str(out), "hardware":hw, "manifest":manifest,
                          "local_model":model_override(), "group":GROUP})
    trainer = build_trainer(policy, tok, ds, a.arm, out, a.steps, a.cap, a.micro, a.seed, a.weight, a.scale)
    params = {k:v for k,v in trainer.model.named_parameters() if v.requires_grad}
    before = {k:v.detach().float().cpu().clone() for k,v in params.items()}
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = trainer.train()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    change = math.sqrt(sum((v.detach().float().cpu()-before[k]).square().sum().item() for k,v in params.items()))
    if not math.isfinite(change) or not math.isfinite(result.training_loss):
        raise RuntimeError("Non-finite loss or adapter update")
    trainer.save_model(str(out/"adapter"))
    dump(out/"history.json", trainer.state.log_history)
    dump(out/"summary.json", dict(steps=trainer.state.global_step, training_seconds=elapsed,
        peak_gib=torch.cuda.max_memory_allocated()/2**30, loss=result.training_loss,
        adapter_update_l2=change, measured_update=change>0))
    print((out/"summary.json").read_text())
    if change == 0:
        print("No measurable parameter change. Inspect reward_groups.jsonl before extending the run.")


if __name__ == "__main__":
    main()

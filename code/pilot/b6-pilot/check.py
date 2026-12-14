"""Offline preflight. Optional --trainer drives the actual pinned trainer on CPU."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from core import GROUP, centered, shaped
from diagnose import report
from grading import grade
from runtime import frozen


def checks():
    for text, gold, expected in [(r"\boxed{\frac{2}{4}}", r"\frac{1}{2}",1),
        ("Final answer: 1,200","1200",1), ("intermediate value 5","5",0),
        (r"\boxed{3} then \boxed{4}", "4",1), (r"\boxed{12", "12",0),
        (r"\boxed{13}", "12",0)]:
        assert grade(text,gold)[0] == expected
    lengths = [8+16*i for i in range(GROUP)]
    groups = []
    for k in range(GROUP+1):
        c = [int(i<k) for i in range(GROUP)]
        b,f,d = [shaped(c,lengths,a) for a in ("dr","fixed","gated")]
        assert abs(sum(centered(d))) < 1e-8 and all(x >= .8 for x,r in zip(d,c) if r)
        if k <= 4:
            assert d == b
        if k in (0,1,8):
            assert d == f
        else:
            assert d != f
        groups.append(dict(qid=f"q{k}",source="test",question="q",gold="1",generation_seconds=1,
            samples=[dict(correct=r,tokens=n,text="x",status="parsed",answer="1",truncated=False)
                     for r,n in zip(c,lengths)]))
    with TemporaryDirectory() as d:
        out = report(groups,Path(d))
        assert out["different_adv_groups"] == 6 and out["eligible_long_short_pairs"] == 3
        assert out["gated_active_groups"] == 4
    _, train = frozen("data","train")
    _, dev = frozen("data","dev")
    _, pilot = frozen("data","pilot")
    assert train[:320] == pilot and len(train)==2000 and len(dev)==200
    assert len({r["qid"] for r in train+dev}) == 2200
    assert [r["source"] for r in pilot[:64]].count("gsm") == 32
    print("PASS: grader fixtures, all 9 success-count cases, diagnostics and split integrity.")


def trainer_check():
    import torch
    from datasets import Dataset
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM, set_seed
    from unittest.mock import patch
    from train import build_trainer
    from sample import sample_group

    set_seed(7)
    torch.set_num_threads(1)
    vocab = {x:i for i,x in enumerate(["[PAD]","[EOS]","[UNK]","q","1","2","work","Answer:"])}
    raw = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    raw.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="[PAD]",eos_token="[EOS]",unk_token="[UNK]")
    tok.chat_template = "{% for m in messages %}{{ m.content }} {% endfor %}"
    tok.padding_side = "left"
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=16,intermediate_size=32,
        num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,pad_token_id=0,eos_token_id=1,
        bos_token_id=1,max_position_embeddings=256))
    # First exercise real .generate(), token cropping, grading and group output.
    row = dict(qid="tiny",question="q",gold="1",source="test",level=None)
    group = sample_group(model.eval(),tok,row,"cpu",4)
    assert len(group["samples"])==GROUP and all(1<=s["tokens"]<=4 for s in group["samples"])
    ds = Dataset.from_list([dict(qid=f"q{i}",gold="1",prompt="q") for i in range(4)])
    # Fix rollouts only for the update test so correctness is mixed deterministically.
    # Include one longer correct answer; right padding after EOS must be ignored.
    def generated(input_ids, **kwargs):
        rows = [[4,1,0,0]]*5 + [[5,1,0,0]]*2 + [[7,4,1,0]]
        return torch.cat((input_ids,torch.tensor(rows,device=input_ids.device)),dim=1)
    import json
    for arm in ("grpo","dr","fixed","gated"):
        base = Qwen2ForCausalLM(model.config)
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            trainer=build_trainer(base,tok,ds,arm,out,2,4,2,41,.2,128,cpu=True)
            before={k:v.detach().clone() for k,v in trainer.model.named_parameters() if v.requires_grad}
            with patch.object(trainer.model,"generate",side_effect=generated):
                result=trainer.train()
            log=json.loads((out/"reward_groups.jsonl").read_text().splitlines()[0])
            assert sum(log["correct"]) == 6 and len(log["rewards"]) == 8
            assert log["tokens"] == [2]*7+[3] and log["rewards"]==shaped(log["correct"],log["tokens"],arm)
            assert trainer.state.global_step==2 and torch.isfinite(torch.tensor(result.training_loss))
            assert any(not torch.equal(before[k],v) for k,v in trainer.model.named_parameters() if k in before)
    print("PASS: genuine tiny CPU generation and four TRL/PEFT trainer updates with controlled rollouts.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trainer",action="store_true")
    args=p.parse_args()
    checks()
    if args.trainer:
        trainer_check()

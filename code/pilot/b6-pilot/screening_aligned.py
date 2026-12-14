"""Prescreen and independently recheck at the same 2048-token budget."""
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import screening_pilot as pilot
from core import digest, dump
from runtime import device_info, load_policy, model_override

SOURCE = Path("runs/screen45")
OUT = Path("runs/screen45-aligned2048")
CHECK = dict(seed=8437, draws=8, batch=2)


def resume_screen(tok, model, candidates):
    by_qid = {r["qid"]:r for r in candidates}
    old_batches = sorted((SOURCE/"screen").glob("batch-*.json"))
    if len(old_batches) != 24:
        raise ValueError("Initial screening is incomplete")
    batches = OUT/"screen"
    batches.mkdir(exist_ok=True)
    rows, enlarged = [], []
    for idx,path in enumerate(old_batches,1):
        old = json.loads(path.read_text())
        truncated = sum(s["truncated"] for r in old["groups"] for s in r["samples"])
        dest = batches/path.name
        if dest.exists():
            new = json.loads(dest.read_text())
        elif truncated:
            new = pilot.generate_batch(tok,model,[by_qid[q] for q in old["qids"]],pilot.SCREEN)
            dump(dest,new)
        else:
            new = old
            dump(dest,new)
        assert new["qids"] == old["qids"]
        for a,b in zip(old["groups"],new["groups"],strict=True):
            assert a["qid"] == b["qid"]
            for s,t in zip(a["samples"],b["samples"],strict=True):
                if not s["truncated"]:
                    assert s==t, (a["qid"],"changed complete sample")
                else:
                    assert t["text"].startswith(s["text"].rstrip("\ufffd")), (a["qid"],"changed prefix")
                    assert t["tokens"] >= s["tokens"]
                    enlarged.append(dict(qid=a["qid"],level=a["level"],previous_correct=s["correct"],
                        correct=t["correct"],still_truncated=t["truncated"]))
        rows.extend(new["groups"])
        print(f"screen2048 batches {idx}/{len(old_batches)}, reused previous batch={not truncated}",flush=True)
    if [r["qid"] for r in rows] != [r["qid"] for r in candidates]:
        raise ValueError("Unexpected candidate ordering")
    dump(OUT/"screen_extensions.json",enlarged)
    print(f"Extended {len(enlarged)} clipped prescreen samples; "
          f"{sum(s['correct']>s['previous_correct'] for s in enlarged)} recovered correct answers",flush=True)
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    orig=json.loads((SOURCE/"config.json").read_text())
    manifest=json.loads(Path("data/manifest.json").read_text())
    assert (orig["model"],orig["revision"]) == (manifest["model"],manifest["revision"])
    candidates=json.loads((SOURCE/"candidates.json").read_text())
    assert digest(candidates)==json.loads((SOURCE/"dataset.json").read_text())["candidate_hash"]
    pilot.COMPLETION_CAP=2048
    pilot.OUT=OUT
    pilot.verified_json(OUT/"config.json",dict(model=orig["model"],revision=orig["revision"],
        hardware=device_info(),max_tokens=pilot.COMPLETION_CAP,
        temperature=orig["temperature"],top_p=orig["top_p"],top_k=orig["top_k"],candidate_hash=digest(candidates),
        screening=pilot.SCREEN,validation=CHECK,selection_seed=pilot.SELECTION_SEED,
        screen_rule="1–2 of 4 correct",check_rule="2–4 of 8 correct with unequal correct lengths"))
    tok,model=load_policy(manifest,model_override())
    model.to("cuda").eval()
    screen=resume_screen(tok,model,candidates)
    plan=pilot.select_recheck(screen)
    validation=pilot.stage("validation",plan,CHECK,tok,model)
    pilot.write_report(validation)
    with ZipFile("../b6-aligned2048-results.zip","w",compression=ZIP_DEFLATED) as archive:
        for p in sorted(OUT.rglob("*")):
            if p.is_file():
                archive.write(p,p)
        for p in ("screening_aligned.py","screening_pilot.py","data/licenses/MATH.txt"):
            archive.write(p)
        archive.write(SOURCE/"candidates.json")
        archive.write(SOURCE/"dataset.json")


if __name__ == "__main__":
    main()

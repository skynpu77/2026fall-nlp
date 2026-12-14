"""Replay batches with truncated samples using the same RNG stream and a longer cap."""
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import screening_pilot as pilot
from core import dump
from runtime import load_policy, model_override

root = pilot.OUT
out = root / "cap2048"
out.mkdir(exist_ok=True)
manifest = json.loads(Path("data/manifest.json").read_text())
tok, model = load_policy(manifest, model_override())
model.to("cuda").eval()
plan = json.loads((root / "validation_plan.json").read_text())
by_id = {row["qid"]:row for row in plan}
pilot.COMPLETION_CAP = 2048
final = []
audit = []
for path in sorted((root/"validation").glob("batch-*.json")):
    old = json.loads(path.read_text())
    count = sum(s["truncated"] for r in old["groups"] for s in r["samples"])
    if not count:
        final.extend(old["groups"])
        continue
    dest = out/path.name
    if dest.exists():
        new = json.loads(dest.read_text())
    else:
        batch = [by_id[qid] for qid in old["qids"]]
        new = pilot.generate_batch(tok,model,batch,pilot.RECHECK)
        dump(dest,new)
    for a,b in zip(old["groups"],new["groups"],strict=True):
        assert a["qid"] == b["qid"]
        for i,(s,t) in enumerate(zip(a["samples"],b["samples"],strict=True)):
            if not s["truncated"]:
                assert s == t, (a["qid"],i,"changed complete sample")
            else:
                # Incomplete UTF-8 at the token boundary may alter one decoded character.
                prefix = s["text"].rstrip("\ufffd")
                assert t["text"].startswith(prefix), (a["qid"],i,"changed incomplete prefix")
                assert t["tokens"] >= s["tokens"]
                audit.append(dict(qid=a["qid"],cohort=a["cohort"],level=a["level"],sample=i,
                    prior_correct=s["correct"],correct=t["correct"],new_tokens=t["tokens"],
                    still_truncated=t["truncated"],status=t["status"]))
    final.extend(new["groups"])
    print(f"{path.name} rechecked {count} prior truncations",flush=True)
assert len(final) == len(plan)
pilot.OUT = out
pilot.write_report(final)
dump(out/"replayed_samples.json",audit)
dump(out/"config.json",dict(only_replayed_affected_batches=True,old_cap=1024,new_cap=2048,
    same_seed=pilot.RECHECK["seed"],same_batch_order=True,prefixes_verified=True,
    clipped_at_old_cap=len(audit)))
tmp = Path("../b6-screening-results-tmp.zip")
with ZipFile(tmp,"w",compression=ZIP_DEFLATED) as archive:
    for path in sorted(root.rglob("*")):
        if path.is_file():
            archive.write(path,path)
    for path in ("screening_pilot.py","screening_cap_check.py","data/licenses/MATH.txt"):
        archive.write(path)
tmp.replace("../b6-screening-results.zip")

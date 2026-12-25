"""Freeze subsets of the previously sealed exams before any new predictions."""
from collections import Counter

from core import digest, write_jsonl
from runtime import frozen
from spec import INPUT, META, OUT, TRAIN_QUESTIONS, lock, sha


def freeze():
    origin = INPUT/"sealed_48h"
    target = OUT/"data"
    target.mkdir(parents=True, exist_ok=True)
    pilot, train = frozen(INPUT/"pilot48","pilot")
    assert len(train) == TRAIN_QUESTIONS
    assert pilot["model"] == META["model"] and pilot["revision"] == META["revision"]
    parent, hard = frozen(origin,"hard")
    hard = [r for level in (4,5) for r in [q for q in hard if q["level"]==level][:32]]
    assert Counter(r["level"] for r in hard) == {4:32,5:32}
    rows = dict(hard=hard, easy=frozen(origin,"easy")[1][:32],
                svamp=frozen(origin,"svamp")[1][:64], dev=frozen(origin,"dev")[1])
    seen=set()
    train_ids={r["qid"] for r in train}
    for name, selected in rows.items():
        ids={r["qid"] for r in selected}
        assert len(ids)==len(selected) and ids.isdisjoint(seen|train_ids), name
        seen.update(ids)
    assert len(rows["easy"])==32 and len(rows["svamp"])==64 and len(rows["dev"])==96
    lock(target/"manifest.json",dict(**META,
         parent_hashes={name:parent["hashes"][name] for name in rows},
         parent_manifest_sha256=sha(origin/"manifest.json"),
         pilot_hash=pilot["hashes"]["pilot"], counts={name:len(v) for name,v in rows.items()},
         hashes={name:digest(v) for name,v in rows.items()}))
    for name, selected in rows.items():
        write_jsonl(target/f"{name}.jsonl",selected)
    print("Frozen evaluation:", {k:len(v) for k,v in rows.items()},flush=True)


if __name__=="__main__":
    freeze()

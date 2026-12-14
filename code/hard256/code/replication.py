"""Independent 256-question replication; separately pool the original 64 for the 320-question estimate."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from analyze import describe, paired_bootstrap, read_evaluation
from core import digest, dump, write_jsonl
from runtime import frozen
from spec import CAPS, DRAWS, OUT, ROOT, SEEDS, jobs, lock, read, sha

def prepare(previous):
    parent_manifest, parent = frozen(previous/'inputs/sealed_48h','hard')
    old_manifest, old = frozen(previous/'run/data','hard')
    assert len(parent)==320 and len(old)==64
    assert old_manifest['parent_hashes']['hard'] == digest(parent)
    by_id={r['qid']:r for r in parent}
    assert all(by_id[r['qid']]==r for r in old)
    used={r['qid'] for r in old}
    rows=[r for r in parent if r['qid'] not in used]
    assert Counter(r['level'] for r in rows)=={4:128,5:128}
    dest=OUT/'data'
    dest.mkdir(parents=True,exist_ok=True)
    lock(dest/'manifest.json',dict(hashes={'hard':digest(rows)},parent_hash=digest(parent),
         prior_hash=digest(old), draws=8, counts={'hard':256},primary='new 256',
         secondary='aggregate of original 64 and new 256', train_seeds=list(SEEDS),
         hard_cap=2048, bootstrap_strata=['source','level']))
    write_jsonl(dest/'hard.jsonl',rows)
    return rows,old

def summary(data,rows):
    strata=[f"{r['source']}:{r['level']}" for r in rows]
    estimates=describe(data,rows,'hard')
    contrasts={}
    for metric,key,absolute in [('pass@1','pass@1',True),('mean_tokens','lengths',True),
                               ('token_change_relative','lengths',False),('pass@8','pass@8',True)]:
        d,e=[np.stack([data[s,a][2048][key] for s in SEEDS]) for a in ('D','E')]
        contrasts[metric]=paired_bootstrap(d,e,strata,absolute)
    return dict(questions=len(rows),responses=len(rows)*8*4,estimates=estimates,
                paired_D_minus_E=contrasts)

def report(previous):
    new,old=prepare(previous)
    new_data,merged={},{}
    elapsed=0.
    for seed,arm in jobs():
        new_metrics,seconds=read_evaluation('hard',new,seed,arm)
        old_metrics,_=read_evaluation('hard',old,seed,arm,previous/'run')
        elapsed+=seconds
        new_data[seed,arm]=new_metrics
        merged[seed,arm]={c:{k:np.concatenate([old_metrics[c][k],v]) for k,v in new_metrics[c].items()} for c in CAPS}
    folder=OUT/'report'
    folder.mkdir(exist_ok=True)
    for name,data,rows in [('independent_256',new_data,new),('combined_320',merged,old+new)]:
        res=summary(data,rows)
        dump(folder/f'{name}.json',res)
    dump(folder/'coverage.json',dict(new_responses=8192,reused_responses=2048,new_decode_seconds=elapsed,
         independent_sha256=sha(folder/'independent_256.json'),combined_sha256=sha(folder/'combined_320.json')))
    print('Verified both cohorts, four checkpoints and all 8192 new responses.',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('prepare','report'))
    parser.add_argument('previous',type=Path)
    args=parser.parse_args()
    if args.stage=='prepare':
        new,old=prepare(args.previous)
        print('Frozen',len(new),'new problems; excluded',len(old),'previously scored problems.')
    else:
        report(args.previous)

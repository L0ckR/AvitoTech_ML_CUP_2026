"""Stage the original supervised choice task on the remaining three quarters of train."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import numpy as np
import polars as pl
from ..choice_expert.data import shard,write,summarize,RAW_TRAIN
from ..choice_expert.data import WORK as OLD
from ..prospective_choices.stage import WORK as ARCHIVE,EXISTING

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-choice-scale')


def main():
    WORK.mkdir(exist_ok=True)
    all_files=json.loads((ARCHIVE/'inventory.json').read_text())
    old_files=json.loads(EXISTING.read_text())
    added=[all_files[name] for name in sorted(all_files.keys()-old_files.keys())]
    assert len(all_files)==512 and len(old_files)==128 and len(added)==384
    with np.load(OLD/'val.npz') as val: known=pl.Series(np.unique(val['uid'][val['uid']>0]))
    with np.load(OLD/'train.npz') as old: old_feeds=old['feed']
    seeds=np.random.SeedSequence(682156).spawn(len(added))
    batches=[];stats={}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for k,(part,counts) in enumerate(pool.map(shard,zip(added,seeds,[known]*len(added))),1):
            batches.append(part)
            for n,c in counts.items():stats[n]=stats.get(n,0)+c
            if k%32==0: print('New supervised shards',k,flush=True)
    merged={k:np.concatenate([p[k] for p in batches]) for k in batches[0]}
    del batches
    assert not np.intersect1d(merged['feed'],old_feeds).size
    assert not np.intersect1d(merged['uid'],known.to_numpy()).size
    info=dict(shards=len(added),counts=stats,summary=summarize(merged,RAW_TRAIN),fit=int((merged['timestamp']<1789689600).sum()))
    write(WORK/'added.npz',merged)
    (HERE/'sample.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info,flush=True)


if __name__=='__main__': main()

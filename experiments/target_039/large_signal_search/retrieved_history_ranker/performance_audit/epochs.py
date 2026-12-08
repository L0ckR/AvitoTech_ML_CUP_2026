"""Replay both source batching counts from the official per-feed lengths, with no model."""
from pathlib import Path
import json
import numpy as np


def main():
    root=Path("/tmp/avito-sequential-transducer")
    val_uids=np.unique(np.concatenate([np.load(f,mmap_mode="r") for f in sorted((root/"val").glob("*/uid.npy"))]))
    excluded=val_uids[val_uids>0]
    global_count=np.zeros(20,dtype="i8")
    kept_count=np.zeros_like(global_count)
    visits=rows=steps=0
    paths=sorted((root/"train").glob("*/size.npy"))
    if len(paths)!=512:
        raise ValueError("Expected all 512 shards")
    for path in paths:
        size=np.load(path,mmap_mode="r")
        uid=np.load(path.with_name("uid.npy"),mmap_mode="r")
        eligible=size[~np.isin(uid,excluded)]
        visits+=len(eligible)
        rows+=int(eligible.sum())
        steps+=(len(eligible)+127)//128
        global_count+=np.bincount((size+15)//16,minlength=20)
        kept_count+=np.bincount((eligible+15)//16,minlength=20)
    budget=np.minimum(512,32768//(np.arange(1,20)*16))
    def batches(counts):
        return int(((counts[1:]+budget-1)//budget).sum())
    result=dict(train_feeds=int(global_count.sum()),ours_eligible=visits,ours_candidates=rows,
                actual_ours_updates_per_epoch=steps,original_global_buckets_all_feeds=batches(global_count),
                original_global_buckets_our_eligible=batches(kept_count))
    Path(__file__).with_name("epochs.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()

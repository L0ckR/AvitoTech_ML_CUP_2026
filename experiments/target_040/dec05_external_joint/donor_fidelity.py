"""Measure donor-rank imitation on the fixed 5,730 unseen test feeds without click labels."""
import json

import numpy as np

from ..dec04_ensemble.mixer import layout
from ..dec04_readout.ridge import digest
from ..dec04_token_distill.distill import rank_stats
from .student import ARMS, DONORS, OUT, PARENT, SEED


def main():
    fit=json.loads((OUT/"results.json").read_text())
    suffix="-gpu" if fit["inference"]=="cuda" else ""
    t,_,n,g=layout("test")
    uid,feed=[t[k].to_numpy() for k in ("user_id","feed_id")]
    with np.load(DONORS/"test-buyer-partition.npz") as roster:
        np.testing.assert_array_equal(feed,roster["feed_id"])
        held=roster["held"]
        allowed=roster["train"]
    training=np.sort(np.random.default_rng(SEED).choice(np.flatnonzero(allowed),4096,replace=False))
    buyer=np.where(uid>0,uid,-1-feed.astype("i8"))
    if held.sum()!=5730 or np.intersect1d(buyer[training],buyer[held]).size:
        raise ValueError("Held donor scores overlap with transfer training")
    path=DONORS/"donors.npy"
    if digest(path)!=fit["protocol"]["external_targets_sha"]: raise ValueError("External files changed")
    row=held[g]
    target=np.load(path,mmap_mode="r")[row].mean(1)
    paths={a:OUT/f"{a}{suffix}-test.npy" for a in ARMS}
    paths["parent"]=PARENT/"source-test.npy"
    result={"held_feeds":int(held.sum()),"held_candidates":int(row.sum()),"agreement":{}}
    for arm,path in paths.items():
        metrics=rank_stats(np.load(path,mmap_mode="r")[row],target,n[held])
        result["agreement"][arm]={k:metrics[k] for k in ("spearman","top1")}
    (OUT/"held-fidelity.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result,flush=True)


if __name__=="__main__":
    main()

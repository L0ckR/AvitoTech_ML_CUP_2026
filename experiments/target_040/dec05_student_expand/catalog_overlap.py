"""Select new source buyers by coverage of evaluation listings, before reading any click labels."""
import argparse
import json

import numba as nb
import numpy as np
from avito_ranker.data.flatten import read_feeds,read_flat

from . import train
from .panel import COUNT, NATIVE, OUT, SEED, digest

DEST=OUT/"catalog-overlap"
ARMS=("uniform","catalog")


@nb.njit
def coverage(ids,off,size,items,lookup):
    signal=np.zeros(len(ids),np.float32)
    for i,feed in enumerate(ids):
        for j in range(size[feed]):
            item=items[off[feed]+j]
            if 0<=item<len(lookup):
                signal[i]+=lookup[item]
        signal[i]/=size[feed]
    return signal


def panel():
    DEST.mkdir(exist_ok=True,parents=True)
    t=read_feeds("train")
    u,n,h,ts=(t[k].to_numpy() for k in ("user_id","M","H","timestamp"))
    with np.load(NATIVE/"panel-context-gaps.npz") as p:
        roster,prob=p["roster"],p["prob"]
    used=np.load(NATIVE/"distilled/source-fidx.npy")
    with np.load(OUT/"paired.npz") as p:
        cal=p["calibration"]
    avoid=np.r_[u[used],*(read_feeds(s)["user_id"].to_numpy() for s in ("val","test"))]
    ok=~np.isin(u[roster],avoid[avoid>0]) & ~np.isin(roster,used)
    rng=np.random.default_rng(SEED+891)
    ids=rng.permutation(np.flatnonzero(ok))
    user=u[roster[ids]]
    _,first=np.unique(user[user>0],return_index=True)
    eligible=np.sort(np.r_[ids[user<=0],ids[user>0][first]])
    if len(used)!=427302 or len(roster)!=630241:raise ValueError("Unexpected student source")
    q,c=np.unique(np.r_[read_flat("val","cand_item_id"),read_flat("test","cand_item_id")],return_counts=True)
    lookup=np.zeros(q[-1]+1,"f4")
    # Rare and common listings each contribute at most one unit per candidate.
    lookup[q]=1/np.sqrt(c)
    score=coverage(roster[eligible],t["cand_off"].to_numpy(),n,read_flat("train","cand_item_id"),lookup)
    ix=roster[eligible]
    cells=((((ts[ix]-ts[roster].min())//43200)*320+n[ix])*5+np.digitize(h[ix],[1,8,32,128]))*11+np.floor(prob[eligible]*10).astype("i4")
    order=rng.permutation(len(ix))
    order=order[np.argsort(cells[order],kind="stable")]
    _,lo,num=np.unique(cells[order],return_index=True,return_counts=True)
    pairs=[]
    for a,m in zip(lo,num,strict=True):
        k=m//3
        if k:
            b=order[a:a+3*k].reshape(-1,3)
            other=b[:,1:]
            pick=other[np.arange(len(b)),np.argmax(score[other],axis=1)]
            pairs.append(np.column_stack((b[:,0],pick)))
    pairs=np.concatenate(pairs)
    a,b=pairs[rng.choice(len(pairs),COUNT,replace=False)].T
    np.testing.assert_array_equal(cells[a],cells[b])
    if np.isin(u[ix[a]][u[ix[a]]>0],u[ix[b]]).any():
        raise ValueError("Shared buyer between control and selected feeds")
    chosen={"uniform":ix[a],"catalog":ix[b],"calibration":cal}
    record={"common_sha":digest(roster),"student_fit":len(used),"source_sha":digest(used),"eligible_known_buyer_deduplicated":len(ix),
            "pairs_before_draw":len(pairs),"pairs":COUNT,"rows":int(n[ix[a]].sum()),
            "match":["candidate count","half-day","history length bin","exploration bin"],
            "score":"mean inverse square root of target frequency for matching listing IDs; val+test IDs only",
            "source_mean_overlap":{"uniform":float(score[a].mean()),"catalog":float(score[b].mean())},
            "source_mean_probability":{"uniform":float(prob[eligible[a]].mean()),"catalog":float(prob[eligible[b]].mean())},
            "sha":{k:digest(x) for k,x in chosen.items()}}
    orig=DEST/"panel.json"
    if orig.exists() and json.loads(orig.read_text())!=record:raise ValueError("Different source selection")
    np.savez(DEST/"paired.npz",**chosen)
    orig.write_text(json.dumps(record,indent=2)+"\n")
    print(record,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel-only",action="store_true")
    args=parser.parse_args()
    if args.panel_only or not (DEST/"panel.json").is_file():panel()
    if not args.panel_only:train.main(DEST,ARMS)

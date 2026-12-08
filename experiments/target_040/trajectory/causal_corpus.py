"""Build a compact training-only corpus for the open two-head causal trajectory encoder."""
import argparse
from datetime import date
import fcntl
import hashlib
from pathlib import Path

import numba as nb
import numpy as np
from avito_ranker.data import flatten
from avito_ranker.features.covisitation import source_feeds
from avito_ranker.features.trajectory_encoder import corpus as published

from neural_prepare import write_json
from ..full_graph.pool import digest
from .corpus import SEED

ROOT = Path(".cache/target040/trajectory/causal-65536")


def build(root,n_donors,before=None):
    train = flatten.read_feeds("train")
    val,test = [flatten.read_feeds(s) for s in ("val","test")]
    banned = np.unique(np.r_[val["user_id"].to_numpy(),test["user_id"].to_numpy()])
    owners = train["user_id"].to_numpy()
    history_length = train["H"].to_numpy()
    before_day = None if before is None else (before-date(1970,1,1)).days
    selected = source_feeds(before_day=before_day)
    selected = selected[(~np.isin(owners[selected],banned[banned>0])) & (history_length[selected]>0)]
    selected = np.sort(np.random.default_rng(SEED).choice(selected,n_donors,replace=False))
    known = owners[selected][owners[selected]>0]
    if len(np.unique(known)) != len(known) or train["timestamp"].to_numpy()[selected].max() >= val["timestamp"].min():
        raise ValueError("Expected one earlier snapshot per known training buyer")
    timestamps = train["timestamp"].to_numpy()[selected]
    if before_day is not None and flatten.moscow_day(timestamps).max() >= before_day:
        raise ValueError("An encoder snapshot crosses the source scoring window")
    n = history_length[selected].astype("i8")
    off = np.r_[0,n.cumsum()]
    source = train["hist_off"].to_numpy()[selected]
    # Reverse the native newest-first vectors inside each complete history.
    rows = np.repeat(source+n-1+off[:-1],n)-np.arange(off[-1])
    fields = {k: flatten.read_flat("train","hist_"+k)[rows] for k in
                    ("item_id","category_id","emb_idx","event_type","event_source")}
    keys, inverse, count = np.unique(fields["item_id"],return_inverse=True,return_counts=True)
    token = inverse.astype("i4")
    del inverse
    # Within the training-only dictionary use the latest observed category and
    # the latest available content, in chronological feed/event order.
    last = np.full(len(keys),-1,"i4")
    order = np.arange(len(token),dtype="i4")
    np.maximum.at(last,token,order)
    cat = fields["category_id"][last]
    changed_categories = np.unique(token[cat[token]!=fields["category_id"]]).size
    has = fields["emb_idx"]>=0
    last.fill(-1)
    np.maximum.at(last,token[has],order[has])
    emb=np.where(last>=0,fields["emb_idx"][last],-1).astype("i4")
    changed_vectors = np.unique(token[has & (emb[token]!=fields["emb_idx"])]).size
    feed_open,new = [np.full(len(token),-1,"i4") for _ in range(2)]
    multi = np.full((len(token),4),-1,"i4")
    et,es=fields["event_type"],fields["event_source"]
    published.next_item_targets(off,token,et,es,feed_open,new)
    published.next_feed_opens(off,token,et,es,multi)
    np.testing.assert_array_equal(multi[:,0],feed_open)
    # Independently reconstruct novel targets from all prefixes of 25 complete histories.
    audited = 0
    for seq in np.linspace(0,len(selected)-1,25,dtype=int):
        lo,hi=off[seq:seq+2]
        seen=set()
        for i in range(lo,hi):
            seen.add(int(token[i]))
            expect = [int(x) for x in token[i+1:hi] if int(x) not in seen]
            correct = []
            for j in range(i+1,hi):
                x = int(token[j])
                if et[j]==1 and es[j]==1 and x not in seen and x not in correct:
                    correct.append(x)
                    if len(correct)==4:
                        break
            if new[i]!=(expect[0] if expect else -1) or multi[i].tolist()!=(correct+[-1]*4)[:4]:
                raise ValueError("The two causal targets differ from direct prefix replay")
            audited += 1
    arrays=dict(seq_off=off,tok_item=token,tok_et=et,tok_es=es,tgt_fe=feed_open,tgt_new=new,
                tgt_fe_multi=multi,keys=keys,emb_idx=emb,item_cat=cat,item_count=count.astype("i4"),
                count_fe=np.bincount(feed_open[feed_open>=0],minlength=len(keys)).astype("i4"),
                count_new=np.bincount(new[new>=0],minlength=len(keys)).astype("i4"),
                seq_split=np.zeros(len(selected),"i1"))
    if before_day is not None:
        arrays.update(seq_feed=train["feed_id"].to_numpy()[selected],seq_owner=owners[selected])
    root.mkdir(parents=True,exist_ok=True)
    for key,arr in arrays.items():
        out=root/(key+".npy")
        stage=out.with_suffix(".partial")
        with stage.open("wb") as stream:
            np.save(stream,arr,allow_pickle=False)
        stage.replace(out)
    proof=dict(source="latest earlier train snapshot per known buyer, independent anonymous snapshots",
               selected=len(selected),known_buyers=len(known),events=len(token),items=len(keys),
               learned_id_items=int((count>=3).sum()),feed_open_positions=int((feed_open>=0).sum()),
               items_with_multiple_categories=int(changed_categories),items_with_multiple_vectors=int(changed_vectors),
               new_item_positions=int((new>=0).sum()),checked_prefixes=audited,seed=SEED,
               excluded_buyers=int((banned>0).sum()),native_feed_sha=hashlib.sha256(train["feed_id"].to_numpy()[selected].tobytes()).hexdigest(),
               source_kernel_sha=digest(Path(published.__file__)),hashes={k:digest(root/(k+".npy")) for k in arrays})
    if before_day is not None:
        proof.update(before_moscow_day=before_day,before_date=before.isoformat(),first_timestamp=int(timestamps.min()),
                     last_timestamp=int(timestamps.max()))
    write_json(root/"complete.json",proof)
    suffix = "" if before is None else "-before-"+before.isoformat()
    write_json(Path(__file__).with_name(f"causal-corpus-{n_donors}{suffix}.json"),proof)
    print({k:v for k,v in proof.items() if k!="hashes"},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--donors",type=int,default=65536)
    p.add_argument("--threads",type=int,default=3)
    p.add_argument("--before",type=date.fromisoformat,help="Keep snapshots strictly before this Moscow calendar date")
    args=p.parse_args()
    nb.set_num_threads(args.threads)
    suffix = "" if args.before is None else "-before-"+args.before.isoformat()
    root=ROOT.with_name(f"causal-{args.donors}{suffix}")
    root.mkdir(parents=True,exist_ok=True)
    with (root/"build.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not (root/"complete.json").exists():
            build(root,args.donors,args.before)

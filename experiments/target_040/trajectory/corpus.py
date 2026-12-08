"""Make click-free trajectory examples from held-buyer-excluded, pre-evaluation history snapshots."""
import argparse
import fcntl
import hashlib
from pathlib import Path

import numba as nb
import numpy as np
from avito_ranker.data import flatten
from avito_ranker.features.covisitation import source_feeds

from neural_prepare import write_json


ROOT = Path(".cache/target040/trajectory")
WINDOWS = (0,4,16,48)
DIM = 3*128+54
SEED = 67117


@nb.njit(cache=True)
def targets(selected, start, length, items, embedding, types, sources, uniforms):
    end = np.zeros(len(selected),np.int32)
    rows = np.full((len(selected),4),-1,np.int64)
    for j in range(len(selected)):
        f = selected[j]
        a, n = start[f], length[f]
        valid = np.empty(n,np.int32)
        count = 0
        for p in range(n-4):
            r = a+p
            if types[r] != 1 or sources[r] != 1 or embedding[r] < 0:
                continue
            repeated = False
            for s in range(r+1,a+n):
                if items[s]==items[r]:
                    repeated = True
                    break
            if not repeated:
                valid[count] = p
                count += 1
        keep = min(count,4)
        for k in range(keep):
            # Select one within each disjoint time segment to cover the trajectory.
            lo, hi = count*k//keep,count*(k+1)//keep
            loc = lo+int((hi-lo)*uniforms[j,k])
            rows[j,k] = a+valid[loc]
        end[j] = keep
    return rows, end


class History:
    def __init__(self, split):
        self.feeds = flatten.read_feeds(split)
        _,_,self.start,self.length = flatten.feed_layout(self.feeds)
        self.embedding = flatten.read_flat(split,"hist_emb_idx")
        self.category = flatten.read_flat(split,"hist_category_id")
        self.bank = flatten.read_item_embeddings(split)

    def contexts(self, starts, lengths):
        output = np.zeros((len(starts),DIM),"f4")
        for j,(a,b) in enumerate(zip(WINDOWS[:-1],WINDOWS[1:],strict=True)):
            t = np.arange(a,b)
            valid = t[None,:]<lengths[:,None]
            rows = np.where(valid,starts[:,None]+t,0)
            idx = self.embedding[rows]
            known = valid & (idx>=0)
            v = self.bank[np.maximum(idx,0)].astype("f4")
            norm = np.linalg.norm(v,axis=2).clip(1e-6)
            weights = known / norm
            summed = np.einsum("bhd,bh->bd",v,weights,dtype="f4")
            output[:,j*128:(j+1)*128] = summed / np.maximum(1,known.sum(1))[:,None]
            feed,slot = np.nonzero(valid)
            cat = self.category[rows[feed,slot]].astype("i4")
            np.add.at(output[:,384:],(feed,cat),1.)
        output[:,384:] /= np.maximum(1,np.minimum(lengths,WINDOWS[-1]))[:,None]
        return output.astype("f2")


def build(args):
    split = History("train")
    users = split.feeds["user_id"].to_numpy()
    known = np.unique(np.concatenate([flatten.read_feeds(s)["user_id"].to_numpy() for s in ("val","test")]))
    known = known[known>0]
    selected = source_feeds()
    selected = selected[~np.isin(users[selected],known)]
    rng = np.random.default_rng(SEED)
    selected = np.sort(rng.choice(selected,size=min(args.donors,len(selected)),replace=False))
    item, et, es = [flatten.read_flat("train",n) for n in ("hist_item_id","hist_event_type","hist_event_source")]
    rows,n = targets(selected,split.start,split.length,item,split.embedding,et,es,rng.random((len(selected),4)))
    feed = np.repeat(selected,n)
    r = rows[rows>=0]
    if not len(r) or not np.all((et[r]==1)&(es[r]==1)&(split.embedding[r]>=0)):
        raise ValueError("Invalid next unseen feed-open targets")
    history_size = split.start[feed]+split.length[feed]-(r+1)
    if np.any(history_size<4):
        raise ValueError("Auxiliary targets require an older context")
    # All source sequences precede both evaluation splits; context starts one event older than the target.
    last_train = int(split.feeds["timestamp"].to_numpy()[selected].max())
    first_val = int(flatten.read_feeds("val")["timestamp"].min())
    if last_train>=first_val or np.isin(users[selected],known).any():
        raise ValueError("Donor selection overlaps assessment")
    directory = args.run/"corpus"
    directory.mkdir(parents=True,exist_ok=True)
    context = np.lib.format.open_memmap(directory/"contexts.partial",mode="w+",dtype="f2",shape=(len(r),DIM))
    for lo in range(0,len(r),1024):
        sl = slice(lo,min(lo+1024,len(r)))
        context[sl] = split.contexts(r[sl]+1,history_size[sl])
    context.flush()
    del context
    (directory/"contexts.partial").replace(directory/"contexts.npy")
    ids = item[r]
    _, inverse, count = np.unique(ids,return_inverse=True,return_counts=True)
    feed_id = split.feeds["feed_id"].to_numpy()[feed]
    arrays = dict(category=split.category[r].astype("i4"),item_id=ids,
                  owner=np.where(users[feed]>0,users[feed].astype("i8"),-1-feed_id.astype("i8")),
                  content=split.bank[split.embedding[r]],log_frequency=np.log(count[inverse]+1.).astype("f4"))
    path = directory/"labels.npz"
    with path.with_suffix(".partial").open("wb") as file:
        np.savez(file,**arrays)
    path.with_suffix(".partial").replace(path)
    receipt = dict(seed=SEED,requested_donors=args.donors,selected_donors=len(selected),represented_donors=int((n>0).sum()),
                   events=len(r),unique_targets=len(count),excluded_users=len(known),context_windows=list(WINDOWS),
                   max_train_time=last_train,first_val_time=first_val,
                   example_sha=hashlib.sha256(r.astype("<i8").tobytes()+feed.astype("<i8").tobytes()).hexdigest())
    write_json(directory/"complete.json",receipt)
    print(receipt,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=ROOT)
    p.add_argument("--donors",type=int,default=262144)
    args = p.parse_args()
    args.run.mkdir(parents=True,exist_ok=True)
    with (args.run/"corpus.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (args.run/"corpus/complete.json").exists():
            build(args)

"""Build the original co-visitation columns with a stable counting sort of item occurrences."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numba as nb
import numpy as np
import polars as pl
from avito_ranker.data.flatten import feed_layout, feed_offsets
from avito_ranker.features import covisitation as native
from avito_ranker.features.store import n_candidates, save_inputs
from avito_ranker.paths import path


@nb.njit(cache=True)
def count_ids(items,count):
    for item in items:
        count[item] += 1


@nb.njit(cache=True)
def ordered_occurrences(items,starts,lengths,cursor,sequences,positions):
    for s in range(len(lengths)):
        for p in range(lengths[s]):
            item = items[starts[s]+p]
            at = cursor[item]
            sequences[at] = s
            positions[at] = p
            cursor[item] += 1


class SequenceIndex:
    def __init__(self,parts):
        details,users,times,constraints = [],[],[],[]
        for split,sel,limited in parts:
            feeds = native.read_feeds(split)
            _,_,off,H = feed_layout(feeds)
            chosen = H[sel]
            details.append((split,sel,off,H,chosen))
            users.append(feeds["user_id"].to_numpy()[sel])
            times.append(feeds["timestamp"].to_numpy()[sel])
            constraints.append(np.full(len(sel),limited,np.bool_))
        self.users = np.concatenate(users).astype(np.int64)
        self.times = np.concatenate(times).astype(np.int64)
        self.only_before = np.concatenate(constraints)
        self.lengths = np.concatenate([g[-1] for g in details]).astype(np.int64)
        self.starts = feed_offsets(self.lengths)
        n = int(self.lengths.sum())
        if n >= np.iinfo(np.int32).max or self.lengths.max(initial=0)>np.iinfo(np.int16).max:
            raise ValueError("Co-visitation index exceeds the published position or corpus range")
        self.items = np.empty(n,np.int32)
        start = 0
        for split,sel,off,H,chosen in details:
            end = start+int(chosen.sum())
            native._gather(sel,off,H,np.asarray(native.read_flat(split,"hist_item_id")),feed_offsets(chosen),self.items[start:end])
            start = end
        cursor = np.zeros(int(self.items.max(initial=0))+1,np.int32)
        count_ids(self.items,cursor)
        self.item_ids = np.flatnonzero(cursor).astype(np.int32)
        self.count = cursor[self.item_ids].astype(np.int64)
        self.first = feed_offsets(self.count) if len(self.count) else np.empty(0,np.int64)
        cursor[self.item_ids] = self.first
        self.occ_sequence = np.empty(n,np.int32)
        self.occ_position = np.empty(n,np.int16)
        ordered_occurrences(self.items,self.starts,self.lengths,cursor,self.occ_sequence,self.occ_position)


def verify():
    rng = np.random.default_rng(39)
    feeds,arrays = {},{}
    for s in ("train","val","test"):
        n = 20
        H = rng.integers(160,240,n)
        H[0]=0
        M = rng.integers(4,20,n)
        feeds[s] = pl.DataFrame(dict(M=M,H=H,hist_off=feed_offsets(H),cand_off=feed_offsets(M),
                                     user_id=rng.integers(0,10,n),timestamp=rng.integers(5,size=n)))
        hist = rng.integers(0,10,H.sum(),dtype=np.int32)
        hist[::2] = 3
        arrays[s] = dict(hist_item_id=hist, hist_hpos=np.concatenate([np.arange(h,dtype=np.int16) for h in H]),
                         cand_item_id=rng.integers(0,12,M.sum(),dtype=np.int32))
    parts = [(s,np.arange(len(f)),s!="train") for s,f in feeds.items()]
    with patch.object(native,"read_feeds",lambda s:feeds[s]),patch.object(native,"read_flat",lambda s,k:arrays[s][k]):
        original = native.SequenceIndex(parts)
        bounded = SequenceIndex(parts)
        for field,a in vars(original).items():
            b = getattr(bounded,field)
            assert a.dtype==b.dtype,field
            np.testing.assert_array_equal(a,b)
        assert original.count.max()>native.MAX_OCCURRENCES
        for split,f in feeds.items():
            a,b = (np.empty((len(arrays[split]["cand_item_id"]),3),np.float32) for _ in range(2))
            native._query(original,split,np.arange(len(f)),a)
            native._query(bounded,split,np.arange(len(f)),b)
            np.testing.assert_array_equal(a,b)
    return dict(index_arrays=len(vars(original)),occurrences=len(original.items),max_occurrences=int(original.count.max()),
                candidates=sum(len(a["cand_item_id"]) for a in arrays.values()),columns=3,bit_equal=True)


def build():
    dest = path("data.feature_cache")
    def missing(s):
        return any(not (dest/s/(k+".npy")).is_file() for k in native.NAMES)
    with patch.object(native,"SequenceIndex",SequenceIndex):
        splits=[s for s in ("val","test") if missing(s)]
        if splits:
            for s,values in native.build_eval(splits).items():
                save_inputs(dest,s,values,False)
        if not missing("train"):
            return
        folder=dest/"train"/".covis"
        folder.mkdir(exist_ok=True)
        progress=folder/"days.json"
        done=json.loads(progress.read_text()) if progress.exists() else []
        scratch=folder/"scores.npy"
        mode="r+" if scratch.exists() else "w+"
        if done and mode!="r+":
            raise FileNotFoundError(scratch)
        scores=np.lib.format.open_memmap(scratch,mode=mode,dtype=np.float32,shape=(n_candidates("train"),3))
        for day,sel in native.train_feeds_by_day():
            if day in done:
                continue
            source=native.source_feeds(before_day=day)
            if len(source) and len(sel):
                index=SequenceIndex([("train",source,False)])
                native._query(index,"train",sel,scores)
                del index
            scores.flush()
            done.append(day)
            pending=progress.with_suffix(".pending")
            pending.write_text(json.dumps(done)+"\n")
            pending.replace(progress)
            print("co-visitation train day",day,len(sel),flush=True)
        save_inputs(dest,"train",native._columns(scores),False)
        del scores
        scratch.unlink()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("verify","build"))
    action=p.parse_args().action
    proof=verify()
    Path(__file__).with_name("covisitation-check.json").write_text(json.dumps(proof,indent=2)+"\n")
    print(proof,flush=True)
    if action=="build":
        build()

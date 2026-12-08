"""Rebuild the published leave-user-out counts by scanning one user's snapshots at a time."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numba as nb
import numpy as np
import polars as pl
from avito_ranker.data.flatten import SPLITS, feed_offsets, n_item_ids, read_feeds, read_flat
from avito_ranker.features import item_counts
from avito_ranker.paths import path


@nb.njit(cache=True)
def add_global(counts, items, types, columns):
    for i in range(len(items)):
        item, event = items[i], types[i]
        counts[item, 0] += 1
        if 0 < event < len(columns) and columns[event]>=0:
            counts[item, columns[event]] += 1


@nb.njit(inline="always")
def slot(keys, item):
    mask = len(keys)-1
    s = (int(item)*2654435761) & mask
    while keys[s] != -1 and keys[s] != item:
        s = (s+1) & mask
    return s


@nb.njit(cache=True, parallel=True)
def correct_users(order, begins, ends, source, times, m, h, co, ho, candidates, history, events, counts, outputs, columns):
    width = counts.shape[1]
    for g in nb.prange(len(begins)):
        start, stop = begins[g], ends[g]
        if times[order[start]] == times[order[stop-1]]:
            continue
        total = 0
        for pos in range(start, stop):
            total += h[order[pos]]
        capacity = 2
        while capacity < 2*total:
            capacity *= 2
        keys = np.full(capacity, -1, np.int32)
        seen = np.zeros((capacity, width), np.int32)
        lo = start
        while lo < stop:
            hi = lo+1
            while hi < stop and times[order[hi]] == times[order[lo]]:
                hi += 1
            # All feeds of the current timestamp query before any of their histories is added.
            if lo > start:
                for pos in range(lo, hi):
                    f = order[pos]
                    split = source[f]
                    if len(outputs[split*width])==0:
                        continue
                    for row in range(co[f], co[f]+m[f]):
                        item = candidates[split][row]
                        s = slot(keys, item)
                        if keys[s] != -1:
                            for e in range(width):
                                outputs[split*width+e][row] = np.float32(counts[item,e]) - np.float32(seen[s,e])
            if hi < stop:
                for pos in range(lo, hi):
                    f = order[pos]
                    split = source[f]
                    for row in range(ho[f], ho[f]+h[f]):
                        item, event = history[split][row], events[split][row]
                        s = slot(keys, item)
                        keys[s] = item
                        seen[s,0] += 1
                        if 0 < event < len(columns) and columns[event]>=0:
                            seen[s,columns[event]] += 1
            lo = hi


def compute(feeds, arrays, n_items, outputs, event_types=None):
    width = len(outputs)//len(feeds)
    event_types=list(range(width)) if event_types is None else list(event_types)
    if event_types[0]!=0 or len(event_types)!=width:
        raise ValueError("First count column must include all history events")
    columns=np.full(max(event_types)+1,-1,np.int32)
    columns[event_types]=np.arange(width,dtype=np.int32)
    counts = np.zeros((n_items, width), np.int32)
    candidates, history, events = (tuple(a[k] for a in arrays) for k in
                                   ("cand_item_id", "hist_item_id", "hist_event_type"))
    for ids, event in zip(history, events, strict=True):
        add_global(counts, ids, event, columns)
    for split, ids in enumerate(candidates):
        if len(outputs[split*width])==0:
            continue
        for start in range(0, len(ids), 1000000):
            span = slice(start, start+1000000)
            values = counts[ids[span]]
            for e in range(width):
                outputs[split*width+e][span] = values[:,e]
    source = np.repeat(np.arange(len(feeds)), [len(f) for f in feeds])
    def cat(key):
        return np.concatenate([f[key].to_numpy() for f in feeds]).astype(np.int64)
    user, times, m, h, co, ho = map(cat, ("user_id", "timestamp", "M", "H", "cand_off", "hist_off"))
    order = np.lexsort((-times, user))
    owners = user[order]
    begins = np.r_[0, np.flatnonzero(np.diff(owners))+1]
    ends = np.r_[begins[1:], len(order)]
    keep = (owners[begins] > 0) & (ends-begins > 1)
    correct_users(order, begins[keep], ends[keep], source, times, m, h, co, ho, candidates, history, events, counts,
                  tuple(outputs),columns)
    return int(keep.sum())


def verify(event_types=(0,1,2,3,4),evaluation_only=False):
    rng = np.random.default_rng(243)
    feats, arrays = [], []
    n, vocab = 50, 18
    for s in range(3):
        m, h = rng.integers(2, 8, n), rng.integers(0, 12, n)
        feats.append(pl.DataFrame(dict(M=m, H=h, cand_off=feed_offsets(m), hist_off=feed_offsets(h),
                                       user_id=rng.integers(0, 14, n, dtype=np.int32),
                                       timestamp=rng.integers(0, 3, n, dtype=np.int64))))
        arrays.append(dict(cand_item_id=rng.integers(vocab, size=m.sum(), dtype=np.int32),
                           hist_item_id=rng.integers(vocab, size=h.sum(), dtype=np.int32),
                           hist_event_type=rng.integers(1, 11, h.sum(), dtype=np.int8),
                           cand_fidx=np.repeat(np.arange(n, dtype=np.int32), m),
                           hist_fidx=np.repeat(np.arange(n, dtype=np.int32), h)))
    width = len(event_types)
    outputs = [np.empty(0 if evaluation_only and split=="train" else len(a["cand_item_id"]),np.float32)
               for split,a in zip(SPLITS,arrays,strict=True) for _ in event_types]
    compute(feats, arrays, vocab, outputs,event_types)
    def flat(split, name, **_kwargs):
        return arrays[SPLITS.index(split)][name]
    with patch.object(item_counts, "read_flat", flat), patch.object(item_counts, "n_item_ids", lambda:vocab), \
         patch.object(item_counts, "read_feeds", lambda s:feats[SPLITS.index(s)]):
        tables = item_counts.load_count_tables(event_types)
        for i, split in enumerate(SPLITS):
            if evaluation_only and split=="train":
                continue
            expected = item_counts.leave_user_out_counts(split, tables, event_types)
            for j,e in enumerate(event_types):
                np.testing.assert_array_equal(expected[item_counts.count_name(e)], outputs[i*width+j])
    return dict(splits=len(feats), feeds=n*len(feats), candidates=sum(len(a["cand_item_id"]) for a in arrays),
                bit_equal_columns=width)


def build(event_types=(0,1,2,3,4),evaluation_only=False):
    diagnostic = verify(event_types,evaluation_only)
    folder = path("data.feature_cache")
    folder.mkdir(parents=True, exist_ok=True)
    feats = [read_feeds(s) for s in SPLITS]
    arrays = [{k:read_flat(s,k) for k in ("cand_item_id","hist_item_id","hist_event_type")} for s in SPLITS]
    with TemporaryDirectory(dir=folder) as tmp:
        files, targets, outputs = [], [], []
        for s,a in zip(SPLITS, arrays, strict=True):
            for e in event_types:
                if evaluation_only and s=="train":
                    outputs.append(np.empty(0,np.float32))
                    continue
                name = item_counts.count_name(e)+".npy"
                staged = Path(tmp)/(s+"-"+name)
                files.append(staged)
                targets.append(folder/s/name)
                outputs.append(np.lib.format.open_memmap(staged,mode="w+",shape=(len(a["cand_item_id"]),),dtype=np.float32))
        groups = compute(feats, arrays, n_item_ids(), outputs,event_types)
        filled=[out for out in outputs if len(out)]
        for f,dest,out in zip(files,targets,filled,strict=True):
            out.flush()
            dest.parent.mkdir(exist_ok=True)
            if dest.exists():
                original = np.load(dest,mmap_mode="r")
                if original.shape != out.shape or any(not np.array_equal(original[i:i+1000000],out[i:i+1000000])
                                                     for i in range(0,len(out),1000000)):
                    raise ValueError(f"Existing counts differ: {dest}")
            else:
                f.rename(dest)
    record = dict(native_fixture=diagnostic,repeated_nonanonymous_users=groups,
                  candidates={s:len(a["cand_item_id"]) for s,a in zip(SPLITS,arrays,strict=True)})
    proof="extra-counts-check.json" if evaluation_only else "counts-check.json"
    Path(__file__).with_name(proof).write_text(json.dumps(record,indent=2)+"\n")
    print(record,flush=True)


if __name__ == "__main__":
    build()

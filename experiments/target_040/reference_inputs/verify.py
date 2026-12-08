"""Check packed slate context against upstream and compare sparse co-visit lookups on a fixed oracle."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numba as nb
import numpy as np
import polars as pl
from avito_ranker.features import covisitation as cv
from avito_ranker.features.names import FEED_CONTEXT_INPUTS
from avito_ranker.paths import path

from neural_prepare import write_json
from .blocks import NAMES, Source, order
from .sequence import index


def context(split):
    source = Source(split)
    upstream = [np.load(path("data.feature_cache")/split/(name+".npy"), mmap_mode="r")
                for name in FEED_CONTEXT_INPUTS]
    columns = [NAMES.index(name) for name in FEED_CONTEXT_INPUTS]
    mismatch = np.zeros(len(columns), "i8")
    maximum = np.zeros(len(columns), "f4")
    for part in order(len(source.feeds), split):
        _, rows, _ = source.ranges(part)
        with np.load(source.cache(int(part))) as packed:
            stored = packed["features"][:,columns]
        for j, ref in enumerate(upstream):
            x = np.nan_to_num(ref[rows], nan=0, posinf=10, neginf=-10).clip(-10,10).astype("f2")
            mismatch[j] += np.count_nonzero(stored[:,j] != x)
            maximum[j] = max(maximum[j], np.abs(stored[:,j].astype("f4") - x.astype("f4")).max())
    return dict(feeds=len(source.feeds), candidates=int(source.n.sum()), context_columns=len(columns),
                mismatches=dict(zip(FEED_CONTEXT_INPUTS, mismatch.tolist(), strict=True)),
                max_absolute_difference=dict(zip(FEED_CONTEXT_INPUTS, maximum.tolist(), strict=True)))


def sequence_oracle():
    # Includes same-buyer, anonymous, repeated history items, an unknown candidate and a zero-length history.
    histories = [[1,2,1,4], [3,2,4], [1,5,2], [], [1,2]]
    counts = np.array([len(h) for h in histories], "i8")
    off = np.r_[0, np.cumsum(counts)[:-1]]
    items = np.array(sum(histories,[]), "i4")
    owned = np.array([18,24,0,0,18], "i4")
    times = np.arange(5,dtype="i4")
    feeds = pl.DataFrame(dict(cand_off=np.arange(5), M=np.ones(5,"i4"), H=counts,
                              hist_off=off, user_id=owned, timestamp=times))
    donors = np.array([0,2,3,4], "i8")
    candidates = np.array([1,2,3,4,8], "i4")
    with patch.object(cv, "read_feeds", return_value=feeds), patch.object(cv, "read_flat", return_value=items):
        full = cv.SequenceIndex([("train",donors,False)])
    with patch("avito_ranker.data.flatten.read_flat", return_value=items):
        sparse = index(donors, candidates, feeds)
    held = np.array([18,24,0], "i4")
    queries = np.tile(candidates, 3)
    query_history = np.tile(np.array([2,1,5],"i4"), 3)
    def compute(idx):
        out = np.empty((15,3),"f4")
        cv._covisitation(np.arange(3), np.arange(3)*5, np.full(3,5), np.arange(3)*3, np.full(3,3),
                         held, np.full(3,10), queries, query_history, np.tile(np.arange(3,dtype="i2"),3),
                         idx.items,idx.starts,idx.lengths,idx.users,idx.times,idx.only_before,idx.item_ids,
                         idx.first,idx.count,idx.occ_sequence,idx.occ_position,out)
        return out
    ref, check = compute(full), compute(sparse)
    np.testing.assert_array_equal(ref, check)
    if np.count_nonzero(ref[:,0]) < 6 or np.array_equal(ref[:5], ref[5:10]):
        raise ValueError("Oracle lacks positive co-visits or the own-user exclusion")
    return dict(query_occurrences=len(ref), nonzero=int(np.count_nonzero(ref[:,0])), bit_equal=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads",type=int,default=2)
    args = p.parse_args()
    nb.set_num_threads(args.threads)
    report = dict(sequence_oracle=sequence_oracle(), context={s:context(s) for s in ("val","test")})
    write_json(Path(__file__).resolve().parent/"parity.json",report)
    print(report,flush=True)

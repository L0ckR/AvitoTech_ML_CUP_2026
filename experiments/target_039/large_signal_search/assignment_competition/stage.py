import argparse
import json
from pathlib import Path
from multiprocessing import get_context

import numpy as np
import polars as pl

from .core import features, NAMES, verify
from ..market.graph import RAW_TRAIN, RAW_VAL, embeddings, unit
from ..witness_choice.stage import WORK as SOURCE
from ..item_pair_towers.data import WORK as TOWERS

HERE = Path(__file__).resolve().parent
WORK = Path('/tmp/avito-assignment-competition')


def binary(path, width):
    return np.memmap(path, mode='r', dtype='i4').reshape(-1, width)


def init(split):
    global counts, candidates, history, cand_off, hist_off, vec, saved, valid_bits, result
    data = SOURCE / split
    counts = binary(data/'counts.bin', 3)
    candidates = binary(data/'cand.bin', 3)
    history = binary(data/'hist.bin', 7)
    cand_off = np.r_[0, counts[:, 1].cumsum()]
    hist_off = np.r_[0, counts[:, 2].cumsum()]
    assert cand_off[-1] == len(candidates) and hist_off[-1] == len(history)
    vec = embeddings(RAW_VAL if split == 'val' else RAW_TRAIN)
    if split == 'val':
        saved = np.load(TOWERS/'events32-val/raw.npy', mmap_mode='r')
        valid_bits = np.load(TOWERS/'events32-val/valid-bits.npy', mmap_mode='r')
    else:
        saved = None
    result = np.lib.format.open_memmap(WORK/(split+'.npy'), mode='r+')


def batch(limits):
    start, end = limits
    audits = 0
    for q in range(start, end):
        c0, c1 = cand_off[q:q+2]
        c = candidates[c0:c1]
        # Rows are stable-sorted by item id. A duplicate slot cannot provide another substitute.
        ids, first, inverse = np.unique(c[:, 0], return_index=True, return_inverse=True)
        x = c[first]
        h = history[hist_off[q]:hist_off[q+1]]
        h = h[(h[:, 5] < 32) & (h[:, 1] >= 0)]
        if not len(h):
            continue
        age = h[:, 5]
        root_rows = c0 + first
        if saved is None or q % 113 == 0:
            hv = unit(np.asarray(vec[h[:, 1]], 'f4'))
            cv = unit(np.asarray(vec[x[:, 1].clip(0)], 'f4'))
            raw = (cv @ hv.T).astype('f2')
            valid = ((x[:, 1, None] >= 0) & (ids[:, None] > 0) & (ids[:, None] != h[:, 0])
                     & np.any(hv != 0, axis=1) & np.any(cv != 0, axis=1)[:, None])
        if saved is not None:
            s = saved[np.ix_(root_rows, age)]
            b = ((valid_bits[root_rows, None] >> age.astype('u4')) & 1).astype(bool)
            if q % 113 == 0:
                np.testing.assert_array_equal(b, valid)
                np.testing.assert_allclose(s[b], raw[b], atol=.001, rtol=0)
                audits += len(s[b])
            raw, valid = s, b
        rng = np.random.default_rng(91271 + q)
        feat = features(raw, valid, x[:, 2], h[:, 2], age, rng)
        eligible = (valid & (x[:, 2, None] == h[:, 2])).any(axis=1)
        feat[~eligible] = 0
        result[c0:c1] = feat[inverse]
    return audits


def main(split, workers):
    WORK.mkdir(exist_ok=True)
    data = SOURCE/split
    counts = binary(data/'counts.bin', 3)
    n = int(counts[:, 1].sum())
    if split == 'val':
        keys = ['feed_id','item_id','target','category_id']
        saved = pl.read_parquet(TOWERS/'events32-val/keys.parquet', columns=keys)
        source = pl.read_parquet(data/'rows.parquet', columns=keys)
        assert source.equals(saved.cast(source.schema))
    out = np.lib.format.open_memmap(WORK/(split+'.npy'), mode='w+', dtype='f4', shape=(n,len(NAMES)))
    del out
    verified = verify()
    tasks = [(j,min(j+300,len(counts))) for j in range(0,len(counts),300)]
    with get_context('fork').Pool(workers,initializer=init,initargs=(split,)) as pool:
        audits = sum(pool.imap_unordered(batch, tasks))
    receipt = dict(split=split, feeds=len(counts), rows=n, direct_checks=audits,
                   independent_constrained_optimizations=verified, columns=NAMES)
    (HERE/(split+'-stage.json')).write_text(json.dumps(receipt, indent=2)+'\n')
    print(receipt, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('split',choices=['production','val'])
    cli.add_argument('--workers',type=int,default=3)
    args = cli.parse_args()
    main(args.split,args.workers)

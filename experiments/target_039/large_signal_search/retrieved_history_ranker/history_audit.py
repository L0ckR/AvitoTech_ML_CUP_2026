"""Verify raw→tail and cached→GPUBlock for one full official shard from each split."""
from pathlib import Path
from time import perf_counter
import json

import numpy as np
import polars as pl
import torch

from .history import CACHE, FIELDS, compact_block, load_shard
from ..sequential_transducer.batches import GPUBlock
from ..sequential_transducer.data import ROOT, vectors
from ..sequential_transducer.stage import inventory


def audit(split, part=0):
    start = perf_counter()
    uncached = load_shard(split, part, cache_root=None)
    raw_seconds = perf_counter() - start
    load_shard(split, part)
    start = perf_counter()
    shard = load_shard(split, part)
    cache_seconds = perf_counter() - start
    for name in (*FIELDS, 'hlen'):
        np.testing.assert_array_equal(getattr(uncached, name), getattr(shard, name))
    names = {'hid': 'history__item_id', **FIELDS}
    actual = pl.read_parquet(inventory(split)[part], columns=['feed_id', *names.values(), 'item_id'])
    raw_index = {int(feed): row for row, feed in enumerate(actual['feed_id'].to_numpy())}
    rng = np.random.default_rng(67933)
    rows = np.unique(np.r_[rng.choice(len(shard), min(96, len(shard)), replace=False),
                           np.argmin(shard.hlen), np.argmax(shard.hlen), np.argmin(shard.size), np.argmax(shard.size)])
    block = GPUBlock(shard, 'cpu')
    gpu_input = block.batch(rows)
    cpu_input = shard.batch(rows)
    np.testing.assert_array_equal(gpu_input['hpad'].numpy(), cpu_input['hpad'])
    np.testing.assert_array_equal(gpu_input['pad'].numpy(), cpu_input['pad'])
    for index, row in enumerate(rows):
        i = raw_index[int(shard.feed[row])]
        h = int(shard.hlen[row])
        n = int(shard.size[row])
        for name, column in names.items():
            val = actual[column][i]
            expected = [] if val is None else val.to_numpy()
            np.testing.assert_array_equal(cpu_input[name][index, :h], expected)
            if name != 'hid':
                np.testing.assert_array_equal(gpu_input[name][index, :h].numpy(), expected)
        np.testing.assert_array_equal(cpu_input['iid'][index, :n], actual['item_id'][i].to_numpy())
    start = perf_counter()
    bank = vectors(split)
    local, lut = compact_block(shard, bank, 'cpu')
    compact_seconds = perf_counter() - start
    for name in ('idx', 'hidx'):
        original = getattr(shard, name)
        mapped = getattr(local.shard, name)
        seen = original >= 0
        np.testing.assert_array_equal(mapped[~seen], -1)
        np.testing.assert_array_equal(local.shard.global_rows[mapped[seen]], original[seen])
    for i in range(0, len(lut), 65536):
        group = slice(i, i+65536)
        np.testing.assert_array_equal(lut[group].numpy(), bank[local.shard.global_rows[group]])
    return dict(shard=part, feeds=len(shard), candidates=int(shard.size.sum()),
                history=int(shard.hlen.sum()), tail_events=int(np.maximum(shard.hlen-128, 0).sum()),
                histories_at_256=int((shard.hlen==256).sum()), traces=len(rows),
                raw_seconds=raw_seconds, cache_seconds=cache_seconds, compact_seconds=compact_seconds,
                compact_rows=len(lut), compact_bytes=lut.numel(),
                cached_bytes=(CACHE / split / f'{part:03d}.npz').stat().st_size)


def main():
    torch.set_num_threads(2)
    result = {split:audit(split) for split in ['train','val','test']}
    totals = {}
    for split in result:
        meta = [json.loads(p.read_text()) for p in (ROOT / split).glob('*/card.json')]
        counts = {field:sum(row[field] for row in meta) for field in
                  ['feeds','rows','positives','total_raw_history','total_used_history','candidate_idx_missing']}
        counts['shards'] = len(meta)
        counts['max_candidates'] = max(row['max_candidates'] for row in meta)
        counts['history_tail_events'] = counts['total_raw_history']-counts['total_used_history']
        counts['estimated_tail_bytes_with_lengths'] = 7*counts['history_tail_events']+2*counts['feeds']
        totals[split] = counts
    result['all_published_cards'] = totals
    dest = Path(__file__).with_name('history-audit.json')
    dest.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()

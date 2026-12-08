"""Exercise missing-value, tie, empty-history, full-history and device-batch conversion."""
import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from .raw_shards import CC, HC, X, load_shard, vectors
from experiments.target_039.large_signal_search.retrieved_history_ranker import domain, history


def synth(root):
    for split in ('train', 'val', 'test'):
        impressions = root / split / 'impressions'
        bank = root / split / 'item_embeddings'
        impressions.mkdir(parents=True)
        bank.mkdir()
        np.arange(4 * 128).astype('i1').tofile(bank / 'data.memmap')
        (bank / 'data.meta').write_text(json.dumps({'shape': [4, 128], 'dtype': 'int8'}))
        frame = pl.DataFrame({'feed_id': [100, 200], 'user_id': [0, 9], 'timestamp': [11, 22]})
        def column(name, rows, dtype):
            return pl.Series(name, rows, dtype=pl.List(dtype))
        columns = [column('user_embedding', [list(range(-64, 64))] * 2, pl.Int8),
                   column('item_id', [[9, 9, 15], [11]], pl.Int32),
                   column('item_id__embedding_idx', [[0, 0, -1], [3]], pl.Int32),
                   column('category_id', [[1, 1, 4], [4]], pl.Int16)]
        columns.extend(column(k, [[float('nan'), .4, .4], [.7]], pl.Float32) for k in X)
        for key, name in HC.items():
            values = ([2, -1] if key == 'hidx' else [4, 1]) * 128
            columns.append(column(name, [None, values], pl.Int32))
        if split != 'test':
            columns.append(column('target', [[0, 1, 0], [1]], pl.Int8))
        if split == 'train':
            columns.append(column('pos', [[8, 0, 2], [1]], pl.Int16))
        frame.with_columns(columns).write_parquet(impressions / 'part-00001-synthetic.parquet')


def check(root, split, path, reference=None):
    source = pl.read_parquet(path)
    shard = load_shard(root, split, path)
    bank = vectors(root, split)
    ids = np.unique([0, len(shard) - 1, np.argmax(shard.hlen), np.argmin(shard.hlen)])
    for row in ids:
        row = int(row)
        batch = shard.batch([row])
        for name, column in CC.items():
            np.testing.assert_array_equal(batch[name][0], source[column][row].to_numpy())
        for name, column in HC.items():
            current = source[column][row]
            expected = current.to_numpy() if current is not None else []
            end = len(expected)
            np.testing.assert_array_equal(batch[name][0], expected)
            np.testing.assert_array_equal(getattr(shard, name)[row, end:], -1 if name == 'hidx' else 0)
        for j, name in enumerate(X):
            x = source[name][row].to_numpy()
            np.testing.assert_array_equal(batch['x'][0, :, j], x)
            rank2 = 2 * (x[:, None] > x[None]).sum(axis=1) + (x[:, None] == x[None]).sum(axis=1) + 1
            rank2[~np.isfinite(x)] = 0
            np.testing.assert_array_equal(shard.rank2[shard.offset[row]:shard.offset[row+1], j], rank2)
    block, lut = history.compact_block(shard, bank, 'cpu')
    gpu_batch = block.batch(ids)
    cpu_batch = shard.batch(ids)
    for key in ('hlen', 'hpad', 'pad', 'rank', 'x', 'htype', 'pos_cell', 'pos', 'target'):
        np.testing.assert_allclose(gpu_batch[key].numpy(), cpu_batch[key], atol=3e-8, rtol=0, equal_nan=True)
    for key in ('idx', 'hidx'):
        valid = cpu_batch[key] >= 0
        np.testing.assert_array_equal(lut.numpy()[gpu_batch[key].numpy()[valid]], bank[cpu_batch[key][valid]])
    with TemporaryDirectory() as cache:
        original = domain.CACHE
        try:
            domain.CACHE = Path(cache)
            probability = domain.exploration(shard)
        finally:
            domain.CACHE = original
    if probability.shape != (len(shard),) or not np.all((probability >= 0) & (probability <= 1)):
        raise ValueError('Invalid exploration probability')
    result = {'split': split, 'source': path.name, 'feeds': len(shard), 'candidates': int(shard.size.sum()),
              'max_history': int(shard.hlen.max()), 'missing_numeric': int(np.isnan(shard.x).sum()),
              'verified_feed_rows': ids.tolist()}
    if reference is not None:
        sys.path.insert(0, str(reference.resolve()))
        from experiments.target_039.large_signal_search.retrieved_history_ranker.inputs import convert

        batch = convert(block, ids, lut, probability)
        np.testing.assert_array_equal(batch.feed_size.numpy(), shard.size[ids])
        np.testing.assert_array_equal(batch.history_length.numpy(), shard.hlen[ids])
        np.testing.assert_array_equal(batch.candidate_mask.numpy(), ~cpu_batch['pad'])
        np.testing.assert_array_equal(batch.candidate_numeric.numpy(), cpu_batch['x'])
        result['converted_extra_shape'] = list(batch.inputs.shape)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path)
    parser.add_argument('--split', choices=('train', 'val', 'test'), default='val')
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as temporary:
        temp = Path(temporary)
        synth(temp)
        report = {'synthetic': [check(temp, split, next((temp / split / 'impressions').glob('*.parquet')))
                                for split in ('train', 'val', 'test')]}
    if args.raw is not None:
        actual = sorted((args.raw / args.split / 'impressions').glob('part-*.parquet'))[0]
        report['official'] = check(args.raw, args.split, actual, args.reference)
    output = json.dumps(report, indent=2) + '\n'
    if args.output:
        args.output.write_text(output)
    print(output)

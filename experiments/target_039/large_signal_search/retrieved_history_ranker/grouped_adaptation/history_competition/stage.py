"""Materialize graph and original author competition inputs in canonical val order."""
from pathlib import Path

import numpy as np
import torch

from ... import extras, train
from ...history import compact_vectors
from ...performance_audit.v9_cpu import sources
from ...v9_stream import data
from .. import features

WORK = Path('/tmp/avito-retrieved-history-ranker/history-competition')


def stage():
    torch.set_num_threads(2)
    bank = train.vectors('val')
    _, _, _, names = sources()
    assert tuple(names.FEED_CONTEXT_INPUTS[:10]) == features.CONTEXT
    manifest = list(extras.NAMES) + list(names.FEED_CONTEXT_INPUTS)
    WORK.mkdir(parents=True, exist_ok=True)
    keys, values = [], []
    for part in train.parts('val'):
        sh = train.load_shard('val', part)
        loc, table = compact_vectors(sh, bank)
        shape = data.layout(loc, ('hidx', 'htype'))
        ctx = data.context_columns('val', part, loc, table, shape, None, False)
        # The ten FT features were staged independently by the production FT pipeline.
        np.testing.assert_array_equal(features.context_values(sh), ctx[:, :10])
        block = train.GPUBlock(loc, 'cpu')
        lookup = torch.as_tensor(table)
        graph = np.empty((len(sh.iid), extras.DIM), 'f4')
        sorted_feeds = np.argsort(sh.size, kind='stable')
        for begin in range(0, len(sh.size), 12):
            ids = sorted_feeds[begin:begin+12]
            batch = train.convert(block, ids, lookup)
            keep = batch.candidate_mask
            rows = batch.candidate_row[keep].numpy()
            graph[rows] = batch.inputs[keep].numpy()
        combined = np.column_stack((graph, ctx))
        if not np.isfinite(combined).all():
            raise ValueError('Non-finite graph or author context feature')
        keys.append(np.column_stack((np.repeat(sh.feed, sh.size), sh.iid)))
        values.append(combined)
        if (part + 1) % 16 == 0:
            print(f'Completed {part + 1} val shards', flush=True)
    keys, values = np.concatenate(keys), np.concatenate(values)
    order = np.lexsort((keys[:, 1], keys[:, 0]))
    with np.load('/tmp/avito-metric-policy/data.npz') as d:
        np.testing.assert_array_equal(keys[order, 0], d['f'])
        np.testing.assert_array_equal(keys[order, 1], d['i'])
    np.save(WORK / 'context.npy', values[order])
    (WORK / 'names.txt').write_text('\n'.join(manifest)+'\n')


if __name__ == '__main__':
    stage()

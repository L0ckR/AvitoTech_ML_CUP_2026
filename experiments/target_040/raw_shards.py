"""Read complete competition Parquets into the existing Shard/GPUBlock layout."""
import json
import re
from pathlib import Path

import numpy as np
import polars as pl

from experiments.target_039.large_signal_search.sequential_transducer.data import Shard
from experiments.target_039.large_signal_search.sequential_transducer.stage import CC, HC, X, pos_bins


def _embedding_spec(raw_root, split):
    if split not in ('train', 'val', 'test'):
        raise ValueError(f'Unknown competition split {split!r}')
    directory = Path(raw_root) / split / 'item_embeddings'
    spec = json.loads((directory / 'data.meta').read_text())
    shape = tuple(spec['shape'])
    if len(shape) != 2 or shape[0] <= 0 or shape[1] != 128 or np.dtype(spec['dtype']) != np.int8:
        raise ValueError(f'Unexpected competition embedding metadata: {spec}')
    return directory, shape


def vectors(raw_root, split):
    """Open the original split-wide 128-dimensional int8 vector lookup table."""
    directory, shape = _embedding_spec(raw_root, split)
    path = directory / 'data.memmap'
    if path.stat().st_size != shape[0] * shape[1]:
        raise ValueError(f'Embedding file size differs from metadata: {path}')
    return np.memmap(path, mode='r', dtype=np.int8, shape=shape)


class _RawShard(Shard):
    def __init__(self, split, part, path, raw, vector_count):
        self.split, self.part, self.path = split, part, path
        if not len(raw) or raw['feed_id'].n_unique() != len(raw) or raw['feed_id'].null_count():
            raise ValueError(f'Expected a nonempty shard with unique feed IDs: {path}')
        for name, column in [('feed', 'feed_id'), ('uid', 'user_id'), ('timestamp', 'timestamp')]:
            setattr(self, name, raw[column].to_numpy().astype('i4', copy=False))

        self.size = raw['item_id'].list.len().to_numpy().astype('i4')
        if self.size.min() < 1:
            raise ValueError(f'Empty slate in {path}')
        self.offset = np.r_[np.int32(0), self.size.cumsum(dtype='i4')]
        train, labeled = split == 'train', split != 'test'
        if ('pos' in raw.columns) != train or ('target' in raw.columns) != labeled:
            raise ValueError(f'Unexpected position/target columns in {split}')
        for column in [*CC.values(), *X, *(['pos'] if train else []), *(['target'] if labeled else [])]:
            if not np.array_equal(raw[column].list.len().to_numpy(), self.size):
                raise ValueError(f'Candidate column {column} differs in length from item_id')

        def flat(column):
            return raw[column].explode().to_numpy()

        for name, column in CC.items():
            values = flat(column)
            if values.dtype.kind != 'i':
                raise ValueError(f'Expected integer values in {column}')
            setattr(self, name, values)
        count = int(self.offset[-1])
        if train:
            self.pos = flat('pos')
            if self.pos.dtype != np.int16 or self.pos.min() < 0:
                raise ValueError('Invalid train position')
            end = np.maximum.reduceat(self.pos, self.offset[:-1])
            self.pos_cell = pos_bins(self.pos, np.repeat(end, self.size))
        else:
            self.pos = np.full(count, -1, np.int16)
            self.pos_cell = np.zeros(count, np.uint16)
        self.target = flat('target') if labeled else np.full(count, -1, np.int8)
        if labeled and (self.target.dtype != np.int8 or self.target.min() < 0 or self.target.max() > 1):
            raise ValueError('Invalid binary supervision')
        self.x = np.column_stack([flat(column) for column in X])
        if self.x.dtype != np.float32 or np.isinf(self.x).any():
            raise ValueError('Expected finite or missing float32 candidate values')
        # Keep NaNs in raw features. Doubled average ranks are exact even for ties.
        rank = 2 * pl.element().fill_nan(None).rank(method='average').fill_null(0)
        self.rank2 = raw.select(pl.col(X).list.eval(rank).explode().cast(pl.UInt16)).to_numpy(order='c')

        if not (raw['user_embedding'].list.len() == 128).fill_null(False).all():
            raise ValueError('Expected 128 vector coordinates per buyer')
        self.user = flat('user_embedding').reshape(len(raw), 128)
        if self.user.dtype != np.int8:
            raise ValueError('Expected int8 buyer vectors')
        lengths = raw[HC['hid']].list.len().fill_null(0).to_numpy()
        if lengths.max() > 256:
            raise ValueError('Published history exceeds 256 events')
        self.hlen = lengths.astype(np.int16)
        valid = np.arange(256)[None, :] < self.hlen[:, None]
        for name, column in HC.items():
            lists = raw[column]
            if not np.array_equal(lists.list.len().fill_null(0).to_numpy(), lengths):
                raise ValueError(f'History length mismatch for {column}')
            events = lists.filter(pl.Series(lengths > 0)).explode().to_numpy()
            if events.dtype.kind != 'i':
                raise ValueError(f'Expected integer values in {column}')
            padded = np.full(valid.shape, -1 if name == 'hidx' else 0, events.dtype)
            padded[valid] = events
            setattr(self, name, padded)
        for indices in (self.idx, self.hidx):
            if indices.min() < -1 or indices.max() >= vector_count:
                raise ValueError('Embedding index outside published split bank')


def load_shard(raw_root, split, path):
    """Return a GPUBlock-compatible shard; path is the Parquet path or its basename."""
    _, shape = _embedding_spec(raw_root, split)
    path = Path(path)
    if path.parent == Path('.'):
        path = Path(raw_root) / split / 'impressions' / path
    match = re.match(r'^part-(\d+)(?:-|\.)', path.name)
    if not match:
        raise ValueError(f'Cannot parse official shard number from {path.name!r}')
    return _RawShard(split, int(match.group(1)), path, pl.read_parquet(path), shape[0])

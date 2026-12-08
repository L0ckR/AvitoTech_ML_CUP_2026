"""Extend the native 128-event shard for GPUBlock using the official pre-show history.

Only the raw four GPUBlock history fields are read on a cache miss. The optional
CPU Shard.batch or explicit .hid will read the fifth raw item-ID field on demand.
Stored tails use 7 bytes/event plus per-feed lengths and a source/prefix receipt.
"""
from functools import lru_cache
from pathlib import Path
import hashlib
import os
import tempfile

import numpy as np
import polars as pl

from ..sequential_transducer.data import Shard
from ..sequential_transducer.stage import inventory

CACHE = Path('/tmp/avito-retrieved-history-ranker/history256')
FIELDS = {'hidx': 'history__item_id__embedding_idx', 'hcat': 'history__category_id',
          'htype': 'history__event_type', 'hsource': 'history__event_source'}
ORIGINAL_WIDTH = 128
FULL_WIDTH = 256


@lru_cache(maxsize=3)
def _paths(split):
    return inventory(split)


def _feed_order(raw_feed, staged_feed):
    if np.array_equal(raw_feed, staged_feed):
        if len(np.unique(raw_feed)) != len(raw_feed):
            raise ValueError('Duplicate raw feed ID')
        return None
    raw_order = np.argsort(raw_feed, kind='stable')
    staged_order = np.argsort(staged_feed, kind='stable')
    if (len(raw_feed) != len(staged_feed) or len(np.unique(raw_feed)) != len(raw_feed)
            or not np.array_equal(raw_feed[raw_order], staged_feed[staged_order])):
        raise ValueError('Raw and staged feed sets differ')
    return raw_order[np.argsort(staged_order)]


def _raw(shard, path, fields):
    frame = pl.read_parquet(path, columns=['feed_id', *fields.values()])
    order = _feed_order(frame['feed_id'].to_numpy(), shard.feed)
    template = frame[next(iter(fields.values()))]
    lengths = template.list.len().fill_null(0).to_numpy().astype(np.int16)
    if lengths.min(initial=0) < 0 or lengths.max(initial=0) > FULL_WIDTH:
        raise ValueError('Unexpected raw history length')
    valid = np.arange(FULL_WIDTH)[None, :] < lengths[:, None]
    full = {}
    for name, column in fields.items():
        s = frame[column]
        if not np.array_equal(s.list.len().fill_null(0).to_numpy(), lengths):
            raise ValueError(f'History length differs for {name}')
        flat = s.filter(pl.Series(lengths > 0)).explode()
        if flat.null_count():
            raise ValueError(f'Missing event value in {name}')
        values = flat.to_numpy()
        prefix = getattr(shard, name)
        if values.size and values.dtype != prefix.dtype:
            raise ValueError(f'Unexpected storage dtype for {name}: {values.dtype}')
        arr = np.full(valid.shape, -1 if name == 'hidx' else 0, prefix.dtype)
        arr[valid] = values
        if order is not None:
            arr = arr[order]
        if not np.array_equal(arr[:, :ORIGINAL_WIDTH], prefix):
            raise ValueError(f'First 128 events differ from staged {name}')
        full[name] = arr
    if order is not None:
        lengths = lengths[order]
    if not np.array_equal(np.minimum(lengths, ORIGINAL_WIDTH), shard.hlen):
        raise ValueError('Prefix lengths differ from staged shard')
    return lengths, full


def _signature(shard, raw_path):
    st = raw_path.stat()
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(shard.feed).view('u1'))
    for field in ('hlen', *FIELDS):
        digest.update(np.ascontiguousarray(getattr(shard, field)).view('u1'))
    return f'v1:{raw_path.name}:{st.st_size}:{st.st_mtime_ns}:{digest.hexdigest()}'


def _write_tail(path, lengths, fields, signature):
    path.parent.mkdir(parents=True, exist_ok=True)
    tail = np.arange(ORIGINAL_WIDTH, FULL_WIDTH)[None, :] < lengths[:, None]
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.partial', delete=False) as f:
        temp = Path(f.name)
    try:
        with temp.open('wb') as f:
            np.savez(f, signature=signature, length=lengths,
                     **{name: values[:, ORIGINAL_WIDTH:][tail] for name, values in fields.items()})
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _load_tail(path, shard, signature):
    with np.load(path, allow_pickle=False) as data:
        if str(data['signature']) != signature:
            return None
        lengths = data['length']
        if (lengths.dtype != np.int16 or lengths.shape != shard.hlen.shape
                or lengths.max(initial=0) > FULL_WIDTH
                or not np.array_equal(np.minimum(lengths, ORIGINAL_WIDTH), shard.hlen)):
            raise ValueError(f'Invalid cached history lengths: {path}')
        tail = np.arange(ORIGINAL_WIDTH, FULL_WIDTH)[None, :] < lengths[:, None]
        full = {}
        for name in FIELDS:
            prefix = getattr(shard, name)
            arr = np.full((len(shard), FULL_WIDTH), -1 if name == 'hidx' else 0, prefix.dtype)
            arr[:, :ORIGINAL_WIDTH] = prefix
            values = data[name]
            if values.shape != (int(tail.sum()),) or values.dtype != prefix.dtype:
                raise ValueError(f'Invalid cached values: {path} {name}')
            arr[:, ORIGINAL_WIDTH:][tail] = values
            full[name] = arr
    return lengths, full


class FullHistoryShard:
    """Read-compatible Shard, retaining native candidates and item-table indices."""
    def __init__(self, base, raw_path, lengths, fields):
        self._base = base
        self._raw_path = raw_path
        self.hlen = lengths
        self.__dict__.update(fields)

    def __len__(self):
        return len(self._base)

    def __getattr__(self, name):
        if name == 'hid':
            lengths, full = _raw(self._base, self._raw_path, {'hid': 'history__item_id'})
            if not np.array_equal(lengths, self.hlen):
                raise ValueError('Raw ID history is not aligned')
            self.hid = full['hid']
            return self.hid
        return getattr(self._base, name)

    batch = Shard.batch


def load_shard(split, part, cache_root=CACHE):
    """Load a complete candidate slate and up to 256 original history events."""
    base = Shard(split, part)
    path = _paths(split)[int(part)]
    cached = None
    destination = None
    if cache_root is not None:
        destination = Path(cache_root) / split / f'{int(part):03d}.npz'
        signature = _signature(base, path)
        if destination.exists():
            cached = _load_tail(destination, base, signature)
    if cached is None:
        lengths, fields = _raw(base, path, FIELDS)
        if destination is not None:
            _write_tail(destination, lengths, fields, signature)
    else:
        lengths, fields = cached
    return FullHistoryShard(base, path, lengths, fields)


class _LocalVectorsShard:
    batch = Shard.batch

    def __init__(self, source, idx, hidx, global_rows):
        self.source = source
        self.idx = idx
        self.hidx = hidx
        self.global_rows = global_rows

    def __getattr__(self, name):
        return getattr(self.source, name)

    def __len__(self):
        return len(self.source)


def compact_vectors(shard, bank=None):
    """Return (GPUBlock-compatible shard, contiguous CPU int8 LUT), preserving -1.

    bank is the original split's np.memmap. IDs in the returned shard are local
    to the returned LUT. .source and .global_rows retain both index spaces.
    """
    from ..sequential_transducer.data import vectors
    if bank is None:
        bank = vectors(shard.split)
    elif not isinstance(bank, np.ndarray):
        if getattr(getattr(bank, 'device', None), 'type', None) != 'cpu':
            raise ValueError('Expected a CPU array or tensor for the original split bank')
        bank = bank.detach().numpy()
    if bank.ndim != 2 or bank.shape[1] != 128 or bank.dtype != np.int8:
        raise ValueError('Expected the published int8 listing vectors')
    original = np.concatenate((shard.idx, shard.hidx.ravel()))
    keys, inverse = np.unique(original, return_inverse=True)
    if keys[0] < -1 or keys[-1] >= len(bank):
        raise ValueError('Unrecognized listing-vector index')
    missing = int(keys[0] == -1)
    keys = keys[missing:]
    if not len(keys):
        # Callers that mask the -1 sentinel after gathering still require row 0.
        keys = np.array([0], dtype=np.int32)
    inverse = inverse.astype(np.int32).ravel() - missing
    cut = len(shard.idx)
    local = _LocalVectorsShard(shard, inverse[:cut], inverse[cut:].reshape(shard.hidx.shape), keys)
    return local, bank[keys]


def compact_block(shard, bank_cpu, device):
    """Create a device-resident complete shard and its matching local lookup table."""
    import torch
    from ..sequential_transducer.batches import GPUBlock
    local, lut = compact_vectors(shard, bank_cpu)
    return GPUBlock(local, device), torch.as_tensor(lut, device=device)

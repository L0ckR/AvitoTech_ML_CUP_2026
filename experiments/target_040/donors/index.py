"""Causal, exact cross-buyer population features on the raw shard's coordinates."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

import numpy as np

from experiments.target_039.large_signal_search.retrieved_history_ranker.population import build, features

NAMES = features.NAMES
REFERENCE = json.loads((build.HERE / 'receipt.json').read_text())
DEFAULT_CACHE = Path(__file__).resolve().parents[3] / '.cache/target040/donors'


def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def lookup_kernel(cache):
    source = build.HERE / 'lookup.cpp'
    digest = checksum(source)
    if digest != REFERENCE['lookup_cpp_sha256']:
        raise ValueError('The reference lookup kernel changed')
    lib = cache / f'lookup-{digest[:16]}.so'
    if not lib.exists():
        with NamedTemporaryFile(dir=cache, suffix='.so', delete=False) as temp:
            pending = Path(temp.name)
        try:
            subprocess.run(['c++', '-O3', '-std=c++17', '-shared', '-fPIC', str(source), '-o', str(pending)], check=True)
            os.replace(pending, lib)
        finally:
            pending.unlink(missing_ok=True)
    fn = ctypes.CDLL(str(lib)).lookup
    arrays = [np.ctypeslib.ndpointer(dtype, flags='C_CONTIGUOUS') for dtype in ('i4', 'u4', 'f4')]
    i4, u4, f4 = arrays
    i = ctypes.c_int
    fn.argtypes = [i, ctypes.c_int64, i, i4, i4, i4, i4, i4, i, u4, u4, i, u4, u4, i, f4]
    fn.restype = None
    return fn


class DonorIndex:
    def __init__(self, cache_path=DEFAULT_CACHE):
        self.cache = Path(cache_path)
        manifest = self.cache / 'index.json'
        self.signature = checksum(manifest)
        self.receipt = json.loads(manifest.read_text())
        if self.receipt['files'] != REFERENCE['source']:
            raise ValueError('Unexpected donor index lineage')
        self.tables = []
        for role in build.ROLE:
            arrays = []
            for suffix in ('ptr', 'post'):
                path = self.cache / f'{role}-{suffix}.bin'
                if path.stat().st_size != self.receipt['files'][path.name]['bytes']:
                    raise ValueError(f'Truncated donor index: {path}')
                arrays.append(np.memmap(path, dtype='u4', mode='r'))
            ptr, post = arrays
            if ptr[0] or ptr[-1] != len(post):
                raise ValueError(f'Invalid {role} CSR offsets')
            self.tables.extend((ptr, post, len(ptr) - 2))
        self.lookup = lookup_kernel(self.cache)

    def for_shard(self, shard, *, cache=True):
        """Return [all native candidate occurrences, 10], with no target or position access."""
        clock, owner, offsets, items, anchors = [np.ascontiguousarray(x, 'i4') for x in
            (shard.timestamp, shard.uid, shard.offset, shard.iid, shard.hid[:, :32])]
        n = len(clock)
        if (shard.split not in ('train', 'val', 'test') or owner.shape != (n,) or
                anchors.shape != (n, 32) or offsets.shape != (n+1,) or offsets[0] != 0 or
                offsets[-1] != len(items) or (np.diff(offsets) < 1).any()):
            raise ValueError('Invalid native donor query coordinates')
        if shard.split != 'train':
            owner = np.zeros_like(owner)  # All known official holders were excluded at construction.
        signature = hashlib.sha256(self.signature.encode())
        for a in (clock, owner, offsets, items, anchors):
            signature.update(memoryview(a).cast('B'))
        dest = self.cache / 'features' / shard.split / f'{shard.part:03d}-{signature.hexdigest()[:24]}.npy'
        if cache and dest.exists():
            x = np.load(dest, mmap_mode='r', allow_pickle=False)
            if x.dtype != np.float16 or x.shape != (len(items), len(NAMES)):
                raise ValueError(f'Invalid cached features: {dest}')
            return x
        x = np.empty((len(items), len(NAMES)), dtype='f4')
        self.lookup(n, build.ORIGIN, build.WIDTH, clock, owner, offsets, items, anchors, 32, *self.tables, x)
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite population features')
        x = x.astype('f2')
        if cache:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=dest.parent, suffix='.npy', delete=False) as temp:
                pending = Path(temp.name)
            try:
                np.save(pending, x, allow_pickle=False)
                os.replace(pending, dest)
            finally:
                pending.unlink(missing_ok=True)
            return np.load(dest, mmap_mode='r', allow_pickle=False)
        return x

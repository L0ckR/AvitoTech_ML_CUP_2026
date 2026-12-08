"""Verify and identify the source index plus all 64+64 delivered feature arrays."""
import hashlib
import shutil
import numpy as np

from .build import HERE, WORK, arr, atomic_json
from .features import cache_path, NAMES
from ...sequential_transducer.data import parts


def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    result={'fields':NAMES,'lookup_cpp_sha256':sha(HERE/'lookup.cpp'),'width_seconds':21600,'source':{},'primary':{}}
    for role in ('shown','history'):
        for name in ('ptr','post'):
            p=WORK/f'{role}-{name}.bin';result['source'][p.name]=dict(bytes=p.stat().st_size,sha256=sha(p))
    for split in ('train','val'):
        pool=parts(split)
        if split=='train':pool=np.random.default_rng(51762).permutation(pool)[:64]
        aggregate=hashlib.sha256();bytes_seen=0;rows=0
        for part in sorted(pool):
            dest=cache_path(split,part);v=np.load(dest,mmap_mode='r'); n=len(arr(split,part,'iid'))
            assert v.shape==(n,len(NAMES)) and v.dtype==np.float16 and np.isfinite(v).all()
            aggregate.update(f'{int(part):03d} {sha(dest)}\n'.encode('ascii'));bytes_seen+=dest.stat().st_size;rows+=n
        result['primary'][split]=dict(shards=len(pool),bytes=bytes_seen,rows=rows,sha256_of_ordered_per_shard_hashes=aggregate.hexdigest())
    result['free_bytes_at_verification']=shutil.disk_usage(WORK).free
    atomic_json(HERE/'receipt.json',result);print(result,flush=True)


if __name__=='__main__':main()

"""Rotate first-touch gathers across disjoint intervals of one actual warm mmap."""
import ctypes
import json
import os
from time import perf_counter
import numpy as np
from .compare import native,gather
from .profile import HERE,residency
from ..history import load_shard
from ...sequential_transducer.data import vectors


def main():
    s=load_shard('train',0);bank=vectors('train');keys=np.unique(np.concatenate((s.idx,s.hidx.ravel())));keys=keys[keys>=0]
    fd=os.open(bank.filename,os.O_RDONLY);native()
    import hashlib
    sha=hashlib.sha256((HERE/'gather.cpp').read_bytes()).hexdigest()[:12]
    fn=ctypes.CDLL('/tmp/avito-retrieved-history-ranker/fast-gather-'+sha+'.so').read_rows
    fn.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_int64,ctypes.c_void_p,ctypes.c_int];fn.restype=ctypes.c_int
    def pread(k,tile):
        dst=np.empty((len(k),128),np.int8)
        if fn(fd,k.ctypes.data,len(k),dst.ctypes.data,tile):raise OSError('read failed')
        return dst
    methods={'numpy':lambda k:bank[k], 'native_prefetch32':lambda k:gather(bank,k,32),
             'pread_row':lambda k:pread(k,1),'pread_64KiB':lambda k:pread(k,512),'pread_2MiB':lambda k:pread(k,16384)}
    keys=list(np.array_split(keys,15));timings={k:[] for k in methods};checks=0;rss=residency(bank)
    for span in range(15):
        region=keys[span];bounds=np.linspace(0,len(region)-2048,5,dtype=int)
        for j in range(5):
            name=list(methods)[(j+span)%5]; sample=region[bounds[j]:bounds[j]+2048];start=perf_counter()
            result=methods[name](sample);elapsed=perf_counter()-start;timings[name].append(elapsed)
            np.testing.assert_array_equal(result,bank[sample]);checks+=len(sample)
    os.close(fd)
    out=dict(memory_resident_before=rss,rows_verified=checks,samples_per_method=15,rows_per_sample=2048,
             seconds_per_30720_rows={m:sum(v) for m,v in timings.items()},seconds_by_location=timings)
    (HERE/'crossover.json').write_text(json.dumps(out,indent=2)+'\n');print(out['seconds_per_30720_rows'],flush=True)

if __name__=='__main__':main()

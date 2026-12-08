"""Form a matched competitor negative control on the physical source slate."""
import ctypes
import json
import subprocess
from pathlib import Path

import numpy as np
import polars as pl

from ..conditional_audience.data import WORK as SOURCE, CUT
from ..market.graph import embeddings, RAW_TRAIN

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-opponent-directions')
KEYS=('doc','j','w','m','jx','wx','mx','category','jp','wp','mp')


def main():
    WORK.mkdir(exist_ok=True)
    so=WORK/'triples.so'
    subprocess.run(['g++','-O3','-march=native','-shared','-fPIC',str(HERE/'triples.cpp'),'-o',str(so)],check=True)
    lib=ctypes.CDLL(str(so));ptr=ctypes.c_void_p
    lib.extract.argtypes=[ctypes.c_int,ptr,ptr,ptr]; lib.extract.restype=ctypes.c_int
    bank=embeddings(RAW_TRAIN)
    chunks=[]
    for ix,path in enumerate(sorted((SOURCE/'parts').glob('*.parquet'))):
        frame=pl.read_parquet(path).sort('doc','pos')
        a=np.ascontiguousarray(frame.select('doc','item_id','item_id__embedding_idx','category_id','target','pos').to_numpy(),dtype='i4')
        assert a[:,2].min()>=0 and a[:,2].max()<len(bank)
        out=np.empty((len(a),3),'i4')
        k=lib.extract(len(a),a.ctypes.data,bank.ctypes.data,out.ctypes.data)
        j,w,m=out[:k].T
        chunks.append(np.column_stack((a[j,0],a[j,1],a[w,1],a[m,1],a[j,2],a[w,2],a[m,2],a[j,3],a[j,5],a[w,5],a[m,5])))
        if ix%100==99:print('shards',ix+1,'examples',sum(map(len,chunks)),flush=True)
    x=np.concatenate(chunks)
    ro=pl.read_parquet(SOURCE/'roster.parquet').sort('doc')
    ts=ro['timestamp'].to_numpy()
    early=ts[x[:,0]]<CUT
    assert ro['user_id'].n_unique()==len(ro)
    assert np.unique(x[:,:2].astype('i8') @ np.array([1000000000,1]),return_counts=True)[1].max()==1
    np.save(WORK/'triples.npy',x)
    stats=dict(columns=KEYS,rows=len(x),source_roster=len(ro),unique_buyers=len(np.unique(x[:,0])),unique_items=len(np.unique(x[:,1])),sourcelast=int(ts.max()))
    for name,b in [('early',early),('held',~early)]:
        stats[name]=dict(rows=int(b.sum()),buyers=len(np.unique(x[b,0])),items=len(np.unique(x[b,1])))
    (HERE/'source.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats,flush=True)

if __name__=='__main__': main()

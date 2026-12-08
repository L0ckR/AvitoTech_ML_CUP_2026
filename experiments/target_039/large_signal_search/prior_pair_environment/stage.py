from pathlib import Path
import ctypes as C
import subprocess
import numpy as np
import polars as pl
from ..reversed_exposures.full.data import WORK as SOURCE, paths, valid

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-prior-pair-environment')

def stage():
    WORK.mkdir(exist_ok=True)
    lib=WORK/'events.so'
    subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(HERE/'events.cpp'),'-o',str(lib)],check=True)
    collect=C.CDLL(str(lib));arr=np.ctypeslib.ndpointer(dtype='i4',ndim=1,flags='C_CONTIGUOUS')
    collect.init.argtypes=[C.c_int,arr,arr,arr,C.c_char_p]
    collect.scan.argtypes=[C.c_int]+[arr]*6
    keep=pl.read_parquet(SOURCE/'snapshots.parquet',columns=['feed_id'])['feed_id'].to_numpy()
    assert np.all(keep[1:]>keep[:-1])
    edge=pl.read_parquet(SOURCE/'panel.parquet').filter(pl.col('flip')==0).sort('key')
    keys=edge['key'].to_numpy()
    edge.select('key','category_id').write_parquet(WORK/'edge.parquet')
    i4=lambda x: np.ascontiguousarray(x,dtype='i4')
    assert collect.init(len(keys),i4(keys>>32),i4(keys%(2**32)),i4(edge['category_id']),str(WORK/'events.bin').encode())
    count=0
    for j,path in enumerate(paths()):
        cols=['item_id','category_id','pos']
        d=valid(pl.read_parquet(path,columns=['feed_id','timestamp',*cols]),keep)
        if not len(d):continue
        offsets=np.r_[0,np.cumsum(d['pos'].list.len().to_numpy(),dtype='i4')].astype('i4')
        count+=collect.scan(len(d),offsets,*[i4(d[k].explode().to_numpy()) for k in cols],i4(d['feed_id']),i4(d['timestamp']))
        if (j+1)%64==0: print(j+1,count,flush=True)
    collect.finish()
    assert (WORK/'events.bin').stat().st_size==count*52

if __name__=='__main__':stage()

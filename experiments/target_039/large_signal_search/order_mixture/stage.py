"""Extract chronological order diagnostics with labels unavailable to the order model."""
import ctypes
import json
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import polars as pl
from ..market.graph import RAW_TRAIN,embeddings
from ..shared_assortment.stage import MANIFEST
from ...position_permutation.score import SCORES
from ...position_permutation import score

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-order-mixture')
CHANNELS=['teacher','f1','f2','f3','f4','f5','user_cos']
ACTIONS=['trend','head','roughness','adjacent_product','cusum']
NAMES=[f'{c}_{a}' for c in CHANNELS for a in ACTIONS]+['cat_lag1','cat_lag2','rq1_lag1','rq1_lag2','rq2_lag1','rq2_lag2']
FILES=json.loads(MANIFEST.read_text())
parts=json.loads((score.HERE/'scoring.json').read_text())
parts=next(v for v in parts.values() if isinstance(v,list) and len(v)==64 and isinstance(v[0],dict) and 'output' in v[0])


def run(part):
    name=part['input']; shard=int(name.split('-')[1]); out=WORK/f'{shard:03}'
    teacher=pl.read_parquet(SCORES/part['output']).sort('feed_id')
    meta=['feed_id','user_id','timestamp']
    fields=['pos','category_id','item_id__embedding_idx',*CHANNELS[1:6]]
    d=(pl.read_parquet(FILES[name],columns=[*meta,'user_embedding',*fields])
        .join(teacher.select('feed_id'),on='feed_id',how='semi').sort('feed_id'))
    assert d.select(meta).equals(teacher.select(meta))
    n=d['pos'].list.len().to_numpy()
    keys=d.select(meta).with_columns(pl.Series('size',n), pl.lit(shard).cast(pl.Int32).alias('shard'))
    rows=d.select(pl.int_range(pl.len()).alias('g'),*fields).explode(fields).sort('g','pos')
    prev=teacher['rank2'].explode().to_numpy()
    assert np.array_equal(teacher['rank2'].list.len().to_numpy(),n)
    g=rows['g'].to_numpy()
    users=d['user_embedding'].explode().to_numpy().reshape(-1,128).astype('f4')
    users/=np.linalg.norm(users,axis=1,keepdims=True).clip(1)
    idx=rows['item_id__embedding_idx'].to_numpy();cs=np.zeros(len(idx),'f4')
    bank=embeddings(RAW_TRAIN)
    for j in range(0,len(idx),20000):
        sl=slice(j,j+20000); v=bank[idx[sl].clip(0)].astype('f4')
        cs[sl]=np.einsum('ij,ij->i',users[g[sl]],v)/np.linalg.norm(v,axis=1).clip(1)
    cs[idx<0]=0
    # Ranks within the complete menu preserve ties in the numeric inputs.
    rr=rows.select(*[pl.col(c).fill_nan(None).rank('average').over('g').fill_null(0).cast(pl.Float32) for c in CHANNELS[1:6]])
    x=np.ascontiguousarray(np.column_stack([prev,rr.to_numpy(),cs]),dtype='f4')
    cat=rows['category_id'].to_numpy().astype('i4')
    book=np.load('/tmp/avito-revisit-duels/rq-train.npy',mmap_mode='r')
    code=np.where(idx>=0,book[idx.clip(0)].astype('i4'),-1)
    pos=rows['pos'].to_numpy().astype('i4'); fid=d['feed_id'].to_numpy().astype('i4')
    off=np.r_[0,n.cumsum(dtype='i8')]
    arr=np.zeros((len(fid),8,len(NAMES)),dtype='f4')
    lib=ctypes.CDLL(str(WORK/'sequence.so'));fn=lib.calculate
    fn.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*7;fn.restype=None
    fn(len(fid),*[a.ctypes.data for a in (off,fid,pos,x,cat,code,arr)])
    assert np.isfinite(arr).all()
    np.save(str(out)+'.npy',arr)
    keys.write_parquet(str(out)+'.parquet')


if __name__=='__main__':
    with get_context('fork').Pool(4) as pool:
        for j,_ in enumerate(pool.imap_unordered(run,parts)):
            if j%16==15: print('Staged',j+1,flush=True)

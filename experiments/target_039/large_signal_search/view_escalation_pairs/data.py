import ctypes
import json
from pathlib import Path
import subprocess
import numpy as np
import polars as pl
from ..conditional_audience.data import WORK as BANK,CUT
from ..exact_covisits.data import FILES
from ..exact_covisits.release.features import VAL
from ..market.graph import RAW_TRAIN,RAW_VAL,embeddings
HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-view-escalation-pairs'); WORK.mkdir(exist_ok=True)
HC=['history__item_id','history__item_id__embedding_idx','history__category_id','history__event_type','history__event_source']
COLS=['item_id','item_id__embedding_idx','category_id']
def train_data():
    lib=WORK/'extract.so'
    subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(HERE/'extract.cpp'),'-o',str(lib)],check=True)
    run=ctypes.CDLL(str(lib)).extract
    ptr=np.ctypeslib.ndpointer(dtype='i4',flags='C_CONTIGUOUS');run.argtypes=[ctypes.c_int]+[ptr]*8
    roster=pl.read_parquet(BANK/'roster.parquet').sort('feed_id')
    ids=roster['feed_id'].to_numpy()
    out=[];examined=0
    # All 512 shards span the corpus. Each donor is preassigned a single eligible snapshot in the full 512.
    for j,path in enumerate(FILES):
        d=pl.read_parquet(path,columns=['feed_id',*HC]).sort('feed_id')
        f=d['feed_id'].to_numpy();loc=np.searchsorted(ids,f).clip(max=len(ids)-1);use=ids[loc]==f
        d=d.filter(pl.Series(use));loc=loc[use];examined+=len(d)
        if not len(d):continue
        hd=d.select(HC);arr=[hd[k].explode().to_numpy().astype('i4') for k in HC]
        lens=hd[HC[0]].list.len().to_numpy()
        # Polars explode emits a scalar null for an empty list. Filter out those rows first.
        if (lens==0).any():
            keep=lens>0;d=d.filter(pl.Series(keep));loc=loc[keep];hd=d.select(HC);lens=lens[keep];arr=[hd[k].explode().to_numpy().astype('i4') for k in HC]
        off=np.r_[0,lens.astype('i8').cumsum()].astype('i4')
        assert len(arr[0])==off[-1]
        res=np.full((len(d),19),-1,'i4');run(len(d),off,*arr,d['feed_id'].to_numpy().astype('i4'),res)
        ok=res[:,0]>=0
        if not ok.any():continue
        sel=off[:-1][ok,None]+res[ok].clip(0);H=sel[:,3:];present=res[ok,3:]>=0
        rr=roster[loc[ok]]
        pos,neg,event=sel[:,:3].T
        assert np.all(arr[0][pos]==arr[0][event]) and np.all(arr[3][event]>=2) and np.all(arr[3][event]<=9) and np.all(arr[4][event]==1)
        assert np.all(arr[4][pos]==arr[4][neg]) and np.all(arr[2][pos]==arr[2][neg])
        assert np.all((np.minimum(pos,neg)-event>=1)&(np.minimum(pos,neg)-event<=24))
        assert np.all(H[present]>np.broadcast_to(np.maximum(pos,neg)[:,None],H.shape)[present])
        out.append(dict(uid=rr['user_id'].to_numpy(),fid=rr['feed_id'].to_numpy(),time=rr['timestamp'].to_numpy(),cat=arr[2][pos],
                        left=arr[1][pos],right=arr[1][neg],left_id=arr[0][pos],right_id=arr[0][neg],common_source=arr[4][pos],
                        pi=res[ok,0],ni=res[ok,1],event_index=res[ok,2],
                        hx=np.where(present,arr[1][H],-1),hc=np.where(present,arr[2][H],-1),ht=np.where(present,arr[3][H],-1),hs=np.where(present,arr[4][H],-1)))
        if (j+1)%32==0:print('shards',j+1,examined,sum(len(z['uid']) for z in out),flush=True)
    z={k:np.concatenate([a[k] for a in out]) for k in out[0]}
    assert len(np.unique(z['uid']))==len(z['uid'])
    assert not ((z['hx']==z['left'][:,None])|(z['hx']==z['right'][:,None])).any()
    assert np.max(z['time'])<int(pl.scan_parquet(str(VAL/'*.parquet')).select(pl.col('timestamp').min()).collect().item())
    n=len(z['uid']);ear=z['time']<CUT
    np.savez(WORK/'pairs.npz',**z)
    info=dict(shards=len(FILES),eligible_independent_buyers=examined,pairs=n,early=int(ear.sum()),held=int((~ear).sum()),first_snapshot=int(z['time'].min()),last_snapshot=int(z['time'].max()),
              median_view_gap=float(np.median(abs(z['pi']-z['ni']))),median_future_distance=float(np.median(np.minimum(z['pi'],z['ni'])-z['event_index'])),mean_context=float((z['hx']>=0).sum(1).mean()),
              context_self_index=0,positive_first_fraction=float((z['pi']>z['ni']).mean()))
    (HERE/'source.json').write_text(json.dumps(info,indent=2)+'\n');print(info,flush=True)
if __name__=='__main__':train_data()

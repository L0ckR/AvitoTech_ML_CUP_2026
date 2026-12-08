"""Keep the raw order and first occurrence of a listing; store event times as sequence indices."""
import argparse
import numpy as np
import polars as pl
from pathlib import Path
from ..analog_witness.stage import WORK as ANALOG,FILES,HIST,HI,HC,KEY,ID,features

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-arrival-context')

def stage_bank(name):
    dest=WORK/name;dest.mkdir(exist_ok=True,parents=True)
    ro=pl.read_parquet(ANALOG/name/'roster.parquet')
    keys=ro[KEY].to_numpy();nn=np.zeros(len(ro),'i4');where=np.full(len(ro),-1,'i4');at=0
    with (dest/'seq.bin').open('wb') as out:
        for p in FILES:
            raw=pl.read_parquet(p,columns=[KEY,HIST,HI,HC])
            f=raw[KEY].to_numpy();ix=np.searchsorted(keys,f)
            use=keys[ix.clip(max=len(keys)-1)]==f
            z=(raw.with_columns(pl.Series('d',ix.astype('i4'))).filter(pl.Series(use)).select('d',HIST,HI,HC)
               .explode(HIST,HI,HC).filter(pl.col(HIST)>0).unique(['d',HIST],keep='first',maintain_order=True)
               .sort('d',maintain_order=True))
            if not len(z):continue
            doc=z['d'].to_numpy();start=np.r_[0,np.flatnonzero(doc[1:]!=doc[:-1])+1]
            codes=doc[start];nn[codes]=np.diff(np.r_[start,len(doc)]);where[codes]=at+start
            z.select(HIST,HI,HC).fill_null(-1).to_numpy().astype('i4').tofile(out);at+=len(doc)
    assert int(nn.sum())==at
    np.column_stack((where,nn,ro['user_id'])).astype('i4').tofile(dest/'docs.bin')
    print(name,'all distinct history events',at,flush=True)

def stage_query(name):
    dest=WORK/name;dest.mkdir(exist_ok=True,parents=True)
    root=features.VAL if name=='val' else features.TEST
    raw=pl.read_parquet(str(root/'*.parquet'),columns=[KEY,HIST,HI,HC]).sort(KEY)
    h=(raw.select(KEY,HIST,HI,HC).explode(HIST,HI,HC).filter(pl.col(HIST)>0)
       .unique([KEY,HIST],keep='first',maintain_order=True))
    hc=np.fromfile(ANALOG/name/'history.bin','i4');assert np.array_equal(hc,h[HIST].to_numpy())
    h.select(HIST,HI,HC).fill_null(-1).to_numpy().astype('i4').tofile(dest/'vectors.bin')
    item=np.memmap(ANALOG/name/'candidate.bin',mode='r',dtype='i4').reshape(-1,3)[:,0]
    terms=np.load(features.OUT[name]/'terms.npy')
    index=np.searchsorted(terms,item).astype('i4')
    assert np.all((item<=0)|(terms[index.clip(max=len(terms)-1)]==item))
    np.where(item>0,index,-1).astype('i4').tofile(dest/'term.bin')
    print(name,'query items',len(item))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=('bank','query'));ap.add_argument('name');a=ap.parse_args()
    (stage_bank if a.mode=='bank' else stage_query)(a.name)

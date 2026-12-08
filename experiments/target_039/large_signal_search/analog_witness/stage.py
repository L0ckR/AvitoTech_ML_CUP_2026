import argparse
import json
from pathlib import Path
import numpy as np
import polars as pl
from ..exact_covisits.data import FILES,HIST,SHARED,KEY,ID
from ..exact_covisits.release import features
from ..exact_covisits.recent.data import WORK as RECENT,DONOR_END
from ..market.graph import RAW_TRAIN,RAW_VAL,embeddings

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-analog-witness')
HC='history__category_id'
HI='history__item_id__embedding_idx'
ITEMS=[ID,'item_id__embedding_idx','category_id']

def donors(name):
    if name=='recent':return pl.read_parquet(RECENT/'donors.parquet').sort('doc')
    if name=='old':return pl.read_parquet(SHARED/'donors.parquet').sort('doc')
    if name not in ('lag','first'):raise ValueError(name)
    excluded=pl.scan_parquet(str(features.VAL/'*.parquet')).select('user_id').filter(pl.col('user_id')>0).unique().collect()['user_id']
    end=DONOR_END-(4 if name=='lag' else 8)*86400
    return (pl.scan_parquet(FILES).select(KEY,'user_id','timestamp')
            .filter((pl.col('timestamp')>=end)&(pl.col('timestamp')<end+3*86400)&(pl.col('user_id')>0)&~pl.col('user_id').is_in(excluded.implode()))
            .collect().sort('user_id','timestamp',KEY,descending=[False,True,False])
            .unique('user_id',keep='first',maintain_order=True).sort(KEY).with_row_index('doc'))

def stage_bank(name):
    out=WORK/name;out.mkdir(exist_ok=True,parents=True)
    bank=donors(name);keys=bank[KEY].to_numpy()
    assert np.all(np.diff(keys)>0) and bank['user_id'].n_unique()==len(bank) and np.array_equal(bank['doc'],np.arange(len(bank)))
    bank.select(KEY,'user_id','timestamp').write_parquet(out/'roster.parquet')
    nn=np.zeros(len(bank),'i4');where=np.full(len(bank),-1,'i4')
    c1=np.full(len(bank),-1,'i4');c2=c1.copy();at=0
    with (out/'events.bin').open('wb') as handle:
        for p in FILES:
            x=pl.read_parquet(p,columns=[KEY,HIST,HI,HC])
            f=x[KEY].to_numpy();ix=np.searchsorted(keys,f);keep=keys[ix.clip(max=len(keys)-1)]==f
            d=(x.with_columns(pl.Series('d',ix.astype('i4'))).filter(pl.Series(keep)).select('d',HIST,HI,HC).explode(HIST,HI,HC)
                .filter((pl.col(HIST)>0)&(pl.col(HI)>=0)&(pl.col(HC)>=0)&(pl.col(HC)<54))
                .unique(['d',HIST],keep='first',maintain_order=True).sort('d',HC,HIST))
            if not len(d):continue
            uid=d['d'].to_numpy()
            start=np.r_[0,np.flatnonzero(uid[1:]!=uid[:-1])+1]
            ids=uid[start];nn[ids]=np.diff(np.r_[start,len(uid)]);where[ids]=at+start
            cat=d[HC].to_numpy()
            hist=np.bincount((np.repeat(np.arange(len(ids)),nn[ids])*54+cat),minlength=len(ids)*54).reshape(-1,54)
            rank=np.argsort(-hist,axis=1,kind='stable');c1[ids]=rank[:,0]
            c2[ids]=np.where(hist[np.arange(len(rank)),rank[:,1]]>0,rank[:,1],-1)
            d.select(HIST,HI,HC).to_numpy().astype('i4').tofile(handle);at+=len(d)
    assert int(nn.sum())==at
    np.column_stack((where,nn,bank['user_id'])).astype('i4').tofile(out/'docs.bin')
    order=np.lexsort((bank['user_id'].to_numpy(),bank['timestamp'].to_numpy(),nn,c2,c1))
    inverse=np.empty(len(order),'i4');inverse[order]=np.arange(len(order),dtype='i4')
    np.column_stack((order,inverse,c1,c2)).astype('i4').tofile(out/'match.bin')
    (HERE/(name+'-bank.json')).write_text(json.dumps(dict(buyers=len(bank),events=at,max_timestamp=int(bank['timestamp'].max())),indent=2)+'\n')
    print(name,len(bank),at,flush=True)

def stage_queries(split):
    out=WORK/split;out.mkdir(exist_ok=True,parents=True)
    path=features.TEST if split=='test' else features.VAL
    x=pl.read_parquet(str(path/'*.parquet'),columns=[KEY,'user_id',*ITEMS,HIST]).sort(KEY)
    c=x.select(KEY,*ITEMS).explode(ITEMS).sort(KEY,ID)
    h=(x.select(KEY,HIST).explode(HIST).filter(pl.col(HIST)>0).unique([KEY,HIST],keep='first',maintain_order=True))
    l=x[ID].list.len().to_numpy();hl=x.select(pl.col(HIST).list.eval(pl.element().filter(pl.element()>0)).list.unique().list.len()).to_series().to_numpy()
    assert np.array_equal(x[KEY].to_numpy(),c[KEY].to_numpy()[np.r_[0,np.cumsum(l)[:-1]]])
    roster=pl.read_parquet(features.OUT[split]/'witness.parquet').select(KEY,ID)
    assert c.select(KEY,ID).cast(roster.schema).equals(roster)
    c.select(*ITEMS).fill_null(-1).to_numpy().astype('i4').tofile(out/'candidate.bin')
    np.column_stack((x['user_id'],l,hl)).astype('i4').tofile(out/'counts.bin')
    h[HIST].to_numpy().astype('i4').tofile(out/'history.bin')
    terms=np.load(features.OUT[split]/'terms.npy',mmap_mode='r')
    np.searchsorted(terms,h[HIST].to_numpy()).astype('i4').tofile(out/'hterm.bin')
    print(split,len(x),len(c),len(h),flush=True)

def source_index(bank,split):
    if bank=='recent':return RECENT/split
    if bank=='old':return features.OUT[split]
    if bank=='lag' and split=='val':return RECENT/'lag-recent'
    raise ValueError((bank,split))

def export_index(bank,split):
    dest=WORK/(bank+'-'+split);dest.mkdir(exist_ok=True,parents=True);src=source_index(bank,split)
    for k,typ in [('indptr','i4'),('docs','i4')]:
        v=np.load(src/(k+'.npy'),mmap_mode='r');assert v.max()<2**31-1
        v.astype(typ,copy=False).tofile(dest/(k+'.bin'))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['bank','queries','index']);ap.add_argument('name');ap.add_argument('split',nargs='?',default='val');a=ap.parse_args()
    if a.mode=='bank':stage_bank(a.name)
    elif a.mode=='queries':stage_queries(a.name)
    else:export_index(a.name,a.split)

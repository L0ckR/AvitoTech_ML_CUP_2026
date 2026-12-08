"""Chronological item supply, demand and exposure-corrected response inside the bounded roster."""
import json
from pathlib import Path
import numpy as np
import numba as nb
import polars as pl
from ..dec04_native.panel import FLAT,OUT as NATIVE
from ..dec04_signal.competition import load
from .collect import OUT

COLS=('log_impressions','log_history_users','log_deep_history','log_clicks','history_to_supply','intent_to_history',
      'response_vs_slots','response_vs_slots_strong','supply_recency','history_recency','new_supply','recent_history')

@nb.njit
def update(ids,day,keep_history,n,h,co,ho,ci,hi,ht,pos,y,offset,values,last):
    for f in ids:
        for j in range(co[f],co[f]+n[f]):
            item=ci[j]
            if item<=0: continue
            values[item,0]+=1
            values[item,1]+=y[j]
            slot=min(300,max(0,int(pos[j])))
            values[item,2]+=offset[min(n[f]//40,7),slot]
            last[item,0]=day
        if not keep_history[f]: continue
        seen=set()
        for j in range(ho[f],ho[f]+h[f]):
            item=hi[j]
            if item<=0 or item in seen: continue
            seen.add(item)
            values[item,3]+=1
            if ht[j]!=1: values[item,4]+=1
            last[item,1]=day

@nb.njit
def tally(ids,n,co,pos,y,count,click):
    for f in ids:
        k=min(n[f]//40,7)
        for j in range(co[f],co[f]+n[f]):
            slot=min(300,max(0,int(pos[j])))
            count[k,slot]+=1
            click[k,slot]+=y[j]

@nb.njit
def score(ids,co,n,ci,day,values,last,dst,starts):
    for ix in ids:
        for k in range(n[ix]):
            item=ci[co[ix]+k]
            if item<=0 or item>=len(values):continue
            cnt,click,pred,h,deep=values[item]
            row=starts[ix]+k
            dst[row,0]=np.log1p(cnt)
            dst[row,1]=np.log1p(h)
            dst[row,2]=np.log1p(deep)
            dst[row,3]=np.log1p(click)
            dst[row,4]=np.log((2+h)/(4+cnt))
            dst[row,5]=np.log((.8+deep)/(2+h))
            dst[row,6]=np.log((.25+click)/(.25+pred))
            dst[row,7]=np.log((2+click)/(2+pred))
            dst[row,8]=np.log1p(day-last[item,0]) if cnt else 3.8
            dst[row,9]=np.log1p(day-last[item,1]) if h else 3.8
            dst[row,10]=np.log1p(cnt)/(1+day-last[item,0]) if cnt else 0
            dst[row,11]=np.log1p(h)/(1+day-last[item,1]) if h else 0


def main():
    with np.load(NATIVE/'panel-context-gaps.npz') as panel: ids=panel['roster']
    with np.load(OUT/'roster.npz') as r: needed=r['ids']
    tab=pl.read_parquet(FLAT/'train/feeds.parquet')
    users=tab['user_id'].to_numpy()
    forbidden=np.concatenate([pl.read_parquet(FLAT/s/'feeds.parquet',columns=['user_id'])['user_id'].to_numpy() for s in ('val','test')])
    ids=ids[~np.isin(users[ids],forbidden[forbidden>0])]
    assert np.isin(needed,ids).all()
    # Read each known buyer's history at its first eligible snapshot; no repeated event counts.
    keep=np.zeros(len(tab),bool)
    known=ids[users[ids]>0]
    _,first=np.unique(users[known],return_index=True)
    keep[known[first]]=True
    keep[ids[users[ids]==0]]=True
    n,h,co,ho,ts=[tab[k].to_numpy().astype('i8') for k in ('M','H','cand_off','hist_off','timestamp')]
    days=((ts+10800)//86400).astype('i4')
    ci,hi,ht,pos,y=[load('train',k) for k in ('cand_item_id','hist_item_id','hist_event_type','cand_pos','cand_target')]
    # The provided flat ID tables use a shared namespace across splits.
    maxid=max(int(ci.max()),int(hi.max()))
    values=np.zeros((maxid+1,5),'f4')
    last=np.zeros((maxid+1,2),'i4')
    ct,click=np.zeros((8,301)),np.zeros((8,301))
    def read(split,co,n,ci,ids,days,dest=None):
        starts=np.cumsum(n)-n
        dest=dest if dest is not None else np.lib.format.open_memmap(OUT/f'{split}-priors-raw.tmp.npy',dtype='f4',mode='w+',shape=(int(n.sum()),len(COLS)))
        for day in np.unique(days[ids]):
            use=ids[days[ids]==day]
            score(use,co,n,ci,int(day),values,last,dest,starts)
        return dest
    def save(name,dest):
        # fp16 transport after numba, which uses f32 buffers.
        target=OUT/f'{name}-priors.npy'
        temp=target.with_suffix('.tmp.npy')
        packed=np.lib.format.open_memmap(temp,mode='w+',dtype='f2',shape=dest.shape)
        for j in range(0,len(dest),500000): packed[j:j+500000]=dest[j:j+500000]
        del packed
        temp.replace(target)
        path=dest.filename
        del dest
        Path(path).unlink()
    sel_days=days[needed]; sel_co=co[needed];sel_n=n[needed]
    work=np.lib.format.open_memmap(OUT/'train-priors-raw.tmp.npy',dtype='f4',mode='w+',shape=(int(sel_n.sum()),len(COLS)))
    for day in np.unique(days[ids]):
        selected=np.flatnonzero(sel_days==day)
        if len(selected):read('train',sel_co,sel_n,ci,selected,sel_days,work)
        add=ids[days[ids]==day]
        # Slot rates are estimated only from days already seen. The first-day prior is fixed.
        pop=(click.sum(0)+1.5)/(ct.sum(0)+75.)
        base=(click+40*pop)/(ct+40.)
        update(add,int(day),keep,n,h,co,ho,ci,hi,ht,pos,y,base,values,last)
        tally(add,n,co,pos,y,ct,click)
        print('finished day',day,len(add),flush=True)
    save('train',work)
    for s in ('val','test'):
        t=pl.read_parquet(FLAT/s/'feeds.parquet')
        d=((t['timestamp'].to_numpy().astype('i8')+10800)//86400).astype('i4')
        assert d.min()>days[ids].max()
        n=t['M'].to_numpy().astype('i8')
        dest=read(s,t['cand_off'].to_numpy(),n,load(s,'cand_item_id'),np.arange(len(t)),d)
        save(s,dest)
    info=dict(columns=list(COLS),source_feeds=len(ids),histories=int(keep.sum()),train_features=len(needed),
              cut='read at midnight MSK before any update from that day; val/test only read frozen tables',max_item_id=maxid)
    (OUT/'priors-source.json').write_text(json.dumps(info,indent=2)+'\n')

if __name__=='__main__':main()

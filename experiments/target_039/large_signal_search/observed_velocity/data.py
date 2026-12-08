"""Observed, strictly past buyer states from the complete train snapshot history."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from ..prospective_choices.stage import WORK as STAGE
from ..market.graph import RAW_TRAIN,RAW_VAL

HERE=Path(__file__).resolve().parent;WORK=Path('/tmp/avito-observed-velocity');TEST=RAW_TRAIN.parent/'test';CUT=1789430400

def normalize(v):
    v=np.asarray(v,dtype='f4');return v/np.linalg.norm(v,axis=-1,keepdims=True).clip(1e-7)

def load_raw(files):
    return pl.scan_parquet(files).select('user_id','timestamp','feed_id','user_embedding',pl.col('history__category_id').list.first().fill_null(-1).alias('cat')).collect()

def build():
    WORK.mkdir(parents=True,exist_ok=True);files=sorted(json.loads((STAGE/'inventory.json').read_text()).values());allraw=load_raw(files)
    assert len(files)==512 and allraw.height==3151208
    val=load_raw(str(RAW_VAL/'impressions/*.parquet')).sort('feed_id');test=load_raw(str(TEST/'impressions/*.parquet')).sort('feed_id')
    forbidden=np.union1d(val['user_id'].to_numpy(),test['user_id'].to_numpy());train=allraw.filter(pl.col('user_id')>0).with_columns(pl.len().over('user_id','timestamp').alias('multiplicity')).sort('user_id','timestamp','feed_id');del allraw
    def native(df):
        return dict(uid=df['user_id'].to_numpy(),time=df['timestamp'].to_numpy(),feed=df['feed_id'].to_numpy(),cat=df['cat'].to_numpy(),vec=df['user_embedding'].explode().to_numpy().astype('i1').reshape(-1,128))
    a=native(train);n=len(train);uid=a['uid'];t=a['time'];valid=(train['multiplicity'].to_numpy()==1)&np.any(a['vec']!=0,axis=1)
    prev=np.where(np.r_[False,(uid[1:]==uid[:-1])&valid[1:]&valid[:-1]],np.arange(n)-1,-1).astype('i4')
    nex=np.where(np.r_[(uid[1:]==uid[:-1])&valid[1:]&valid[:-1],False],np.arange(n)+1,-1).astype('i4')
    earlier=prev[prev.clip(0)];earlier[prev<0]=-1
    banned=np.isin(uid,forbidden);held_users=np.unique(uid[t>=CUT]);a.update(prev=prev,nex=nex,earlier=earlier,valid=valid,excluded=banned)
    # Source windows with all timestamps on one side of the cutoff. Remove all later buyers from earlier model fitting.
    a['fit']=(~banned)&(t<CUT)&~np.isin(uid,held_users);a['held']=(~banned)&(t>=CUT)
    np.savez(WORK/'train.npz',**a)
    ends=np.flatnonzero(np.r_[uid[:-1]!=uid[1:],True]);ids=uid[ends];summary={}
    for s,df in [('val',val),('test',test)]:
        b=native(df);owner=b['uid'];j=np.searchsorted(ids,owner).clip(max=len(ids)-1);p=ends[j];match=(ids[j]==owner)&(owner>0)&valid[p]&(t[p]<b['time'])&np.any(b['vec']!=0,axis=1)
        b['prev']=np.where(match,p,-1).astype('i4');b['earlier']=np.where(match,prev[p],-1).astype('i4');np.savez(WORK/f'{s}.npz',**b)
        age=(b['time'][match]-t[p[match]])/86400;summary[s]=dict(feeds=len(df),with_prev=int(match.sum()),known_with_any_earlier_train=int(((ids[j]==owner)&(owner>0)&(t[p]<b['time'])).sum()),anonymous=int((owner==0).sum()),with_two_prior=int((b['earlier']>=0).sum()),age_days_q10_q50_q90=np.quantile(age,[.1,.5,.9]).tolist(),first_utc=int(b['time'].min()),last_utc=int(b['time'].max()))
    summary['train']=dict(all_feeds=3151208,rows_known=n,unique_buyers=len(ids),duplicate_or_zero_rows=int((~valid).sum()),pairs=int(((prev>=0)&~banned).sum()),triples=int(((prev>=0)&(nex>=0)&~banned).sum()),quadruples=int(((earlier>=0)&(nex>=0)&~banned).sum()),first_utc=int(t.min()),last_utc=int(t.max()))
    (HERE/'coverage.json').write_text(json.dumps(summary,indent=2)+'\n');print(summary,flush=True)

if __name__=='__main__':build()

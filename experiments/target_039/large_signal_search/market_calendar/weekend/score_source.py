"""Score weekend decisions on real response labels of untouched position-compatible long feeds."""
import json
from pathlib import Path
import lightgbm as lgb
import numpy as np
import polars as pl
from ..stage import FILES,topics
from ..codebook import WORK
from .match import OUT,HERE,selected_roster,FIRST,SAT
from ...market.graph import RAW_TRAIN,embeddings
from ...choice_expert.evaluate import ranked_metrics,components
from ...exact_covisits.release.features import TEST
COL=['item_id','item_id__embedding_idx','category_id','target']+[f'f{i}' for i in range(1,6)]
KEYS=['feed_id','timestamp','user_id','user_embedding','history__item_id__embedding_idx','history__category_id']

def unit(x):
    x=x.astype('f4')
    return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1e-7)

def features(frame,emb,sid,group):
    frame=frame.sort('feed_id')
    feed=frame['feed_id'].to_numpy()
    n=frame['item_id'].list.len().to_numpy().astype('i4')
    row=np.repeat(np.arange(len(n)),n)
    def flat(k):
        return frame[k].explode().to_numpy()
    ix,c,ii,y=[flat(k) for k in ['item_id__embedding_idx','category_id','item_id','target']]
    qs=unit(emb[ix.clip(0)]);qs[ix<0]=0
    node=topics(ix,c,sid)
    user=unit(flat('user_embedding').reshape(-1,128))
    hmax=np.full(len(ii),-1.,'f4');hcount=np.zeros(len(ii),'f4')
    for col in range(6):
        hh=frame.select(pl.col('history__item_id__embedding_idx').list.get(col,null_on_oob=True).fill_null(-1)).to_series().to_numpy()
        hc=frame.select(pl.col('history__category_id').list.get(col,null_on_oob=True).fill_null(-1)).to_series().to_numpy()
        vec=unit(emb[hh.clip(0)])
        sim=np.einsum('ij,ij->i',qs,vec[row])
        hmax=np.maximum(hmax,np.where(hh[row]>=0,sim,-1));hcount+=(c==hc[row])
    x=np.column_stack([*(flat('f'+str(k)) for k in range(1,6)),c,node,np.einsum('ij,ij->i',qs,user[row]),hmax,hcount,np.log1p(n[row])]).astype('f4')
    return dict(x=x,y=y.astype('i1'),feed=feed[row],item=ii,t=frame['timestamp'].to_numpy()[row],group=group[feed[row]],node=node)

def stage():
    with np.load(WORK/'source.npz') as data:
        feeds=data['feed_id'];ts=data['timestamp'].astype('i8')
    day=(ts+10800)//86400
    roster=selected_roster();exp=np.isin(feeds,roster['selected_feed_id']);ctl=np.isin(feeds,roster['control_feed_id'])
    assert not (exp&ctl).any()
    rng=np.random.default_rng(19684)
    train=rng.choice(np.flatnonzero((day<FIRST)&~exp&~ctl),24000,replace=False)
    # All eligible test rosters; no cherry-picking based on target, logits or model.
    held=(day>=FIRST)&(exp|ctl)
    rr=np.r_[train,np.flatnonzero(held)]
    assignment=np.zeros(feeds.max()+1,'i1')
    assignment[feeds[held&exp]]=1;assignment[feeds[held&ctl]]=2
    select=pl.Series(feeds[rr]).implode()
    emb=embeddings(RAW_TRAIN);sid=np.load(WORK/'train-sid.npy',mmap_mode='r')
    parts=[]
    for p in FILES:
        frame=pl.scan_parquet(p).select(*KEYS,*COL).filter(pl.col('feed_id').is_in(select)).collect()
        if len(frame):parts.append(features(frame,emb,sid,assignment))
    data={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    order=np.lexsort((data['item'],data['feed']))
    assert np.unique(data['feed']).size==len(rr)
    np.savez(OUT/'panel.npz',**{k:v[order] for k,v in data.items()})

def main():
    if not (OUT/'panel.npz').exists():stage()
    with np.load(OUT/'panel.npz') as d: data={k:d[k] for k in d.files}
    x,y,f,i,t,g,node=(data[k] for k in ['x','y','feed','item','t','group','node'])
    train=g==0
    a,counts=np.unique(f[train],return_counts=True)
    model=lgb.train(dict(objective='binary',num_leaves=24,min_data_in_leaf=400,learning_rate=.09,
             num_threads=4,verbosity=-1,force_col_wise=True,seed=48965),lgb.Dataset(x[train],y[train],
             weight=100/np.repeat(counts,counts),categorical_feature=[5,6]),num_boost_round=80)
    base=model.predict(x[~train],raw_score=True,num_threads=4).astype('f4')
    y,f,i,t,g,node=(a[~train] for a in [y,f,i,t,g,node])
    day=(t.astype('i8')+10800)//86400
    output={};samples={}
    public=pl.scan_parquet(str(TEST/'*.parquet')).select('timestamp').filter(pl.col('timestamp')<=1790497920).collect()['timestamp'].to_numpy().astype('i8')
    assert len(public)==8580
    def slots(t):
        local=t.astype('i8')+10800
        return ((local//86400+3)%7)*6+local%86400//14400
    freq=np.bincount(slots(public),minlength=42)/len(public)
    for period,mask in [('first',(day>=FIRST)&(day<SAT)),('second',day==SAT)]:
        weights=np.load(OUT/f'{period}.npz')
        for kind,arm in [('random_like',1),('comparable_control',2)]:
            sub=mask&((day+3)%7>=5)&(g==arm)
            b,yy,ff,ii,tt=base[sub],y[sub],f[sub],i[sub],node[sub]
            group={}
            bv,bt=ranked_metrics(b,ff,ii,yy)
            for name in ['real','shuffle']:
                v=weights[name]
                alt=(b.astype(float)+np.where(tt>=0,v[tt.clip(0)],0)).astype('f4')
                nd,top=ranked_metrics(alt,ff,ii,yy);delta=nd-bv
                starts,_=components(ff)
                samples.setdefault((kind,name),[]).append((slots(t[sub][starts]),delta))
                group[name]={'baseline':float(bv.mean()),'ndcg':float(nd.mean()),'delta':float(delta.mean()),
                     'action_or_keep_oracle':float(delta.clip(0).mean()),'improved':int((delta>1e-12).sum()),
                     'harmed':int((delta< -1e-12).sum()),'first_fixed':int(((yy[top]>0)&(yy[bt]==0)).sum()),
                     'first_lost':int(((yy[top]==0)&(yy[bt]>0)).sum()),'feeds':len(nd),'rows':len(ff)}
            output[period+'_'+kind]=group
    transfer={}
    for (kind,name),parts in samples.items():
        cell=np.concatenate([p[0] for p in parts]);gap=np.concatenate([p[1] for p in parts]);idx=np.flatnonzero(freq)
        assert all((cell==k).any() for k in idx)
        transfer[kind+'_'+name]={'delta':float(sum(freq[k]*gap[cell==k].mean() for k in idx)),'oracle_action_or_keep':float(sum(freq[k]*gap[cell==k].clip(0).mean() for k in idx)),'cells':int(len(idx)),'min_source_feeds_per_public_cell':int(min((cell==k).sum() for k in idx))}
    report={'public_calendar_reweighted_source':transfer,'source_model_fit_buyers':len(a),'source_model_fit_rows':int(train.sum()),'reports':output}
    (HERE/'panel.json').write_text(json.dumps(report,indent=2)+'\n')
    print({k:(v['real']['feeds'],v['real']['delta'],v['real']['action_or_keep_oracle']) for k,v in output.items()},flush=True)

if __name__=='__main__':main()

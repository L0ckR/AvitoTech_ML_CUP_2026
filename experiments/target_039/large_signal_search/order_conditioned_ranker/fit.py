import argparse
import gc
import json
import os
import time
import numpy as np
import polars as pl
import lightgbm as lgb
from scipy.stats import rankdata
from catboost import CatBoostRanker,Pool
from .stage import HERE,WORK,FEATURES,CUTS
from ..choice_expert.evaluate import RAW
from ..order_mixture.select import separation,paired

Q=np.array([.1,.3,.5,.7,.9])
INTER=['f1_feed_rank','f2_feed_rank','f4_feed_rank','f5_feed_rank','embedding_cosine_feed_rank','history_cosine_max','history_category_id_recency']
ARMS=['ordinary','real','shuffled']

def stages():
    paths=sorted(WORK.glob('*.meta.parquet'))
    assert len(paths)==64,len(paths)
    return [(p,WORK/p.name[:3]) for p in paths]

def selector():
    blocks=stages()
    h=pl.concat([pl.read_parquet(p) for p,root in blocks])
    data=np.concatenate([np.load(root.with_suffix('.order.npy')) for p,root in blocks])
    n=h['size'].to_numpy()
    train=h['role'].to_numpy()==1;late=~train
    users=pl.scan_parquet(str(RAW/'*.parquet')).select('user_id').collect()['user_id'].unique().to_numpy()
    train&=~np.isin(h['user_id'].to_numpy(),users[users>0])
    assert not np.intersect1d(h.filter(train).filter(pl.col('user_id')>0)['user_id'],h.filter(late)['user_id']).size
    def features(rows,side,fake):
        return np.column_stack((np.log1p(n[rows]),data[rows,side,fake])).astype('f4')
    x=np.vstack([features(train,side,fake) for fake in range(2) for side in range(2)])
    y=np.repeat([1,0],train.sum()*2)
    model=lgb.train(dict(objective='binary',learning_rate=.075,num_leaves=31,min_data_in_leaf=160,
        lambda_l2=8,num_threads=2,verbosity=-1,force_col_wise=True,max_bin=95,seed=54191),
        lgb.Dataset(x,label=y),num_boost_round=105)
    model.save_model(str(WORK/'selector.txt'))
    score=np.array([[model.predict(features(late,side,j),num_threads=2) for j in range(2)] for side in range(2)]).transpose(2,0,1).astype('f4')
    k=h.filter(late);size=k['size'].to_numpy(); 
    # Transfer both side scores jointly between different slates, with progressively relaxed metadata calipers for singleton strata.
    u=k['timestamp'].to_numpy()//86400;dom=k['dom'].to_numpy();rng=np.random.default_rng(174433)
    idx=np.arange(len(k));donor=idx.copy();remaining=np.ones(len(k),bool)
    for bins in [(size//5,u,dom),(size//10,u,dom),(size//20,u),(np.digitize(size,CUTS),), (np.zeros(len(k), 'i4'),)]:
        take=np.flatnonzero(remaining)
        if not len(take):break
        order=take[np.lexsort(tuple([rng.random(len(take))]+[b[take] for b in bins]))]
        breaks=np.zeros(len(order)-1,bool)
        for b in bins:breaks |= b[order[1:]]!=b[order[:-1]]
        st=np.r_[0,np.flatnonzero(breaks)+1];nn=np.diff(np.r_[st,len(order)])
        p=np.roll(order,-1);p[st+nn-1]=order[st];use=np.repeat(nn>1,nn);donor[order[use]]=p[use];remaining[order[use]]=False
    assert np.unique(donor).size==len(k)
    # Finite conditional distributions under two policies, learned only on earlier than official train menus.
    qtile=np.empty((len(CUTS)+1,2,len(Q)),dtype='f4');lengthbin=np.digitize(size,CUTS)
    audit=dict(source_classifier_feeds=int(train.sum()),source_classifier_rows=len(x),late_ranker_feeds=len(k),selection_power={},
        donor_reassigned=float((donor!=idx).mean()),donor_median_length_difference=float(np.median(abs(size.astype('i4')-size[donor]))),
        donor_same_day=float((u==u[donor]).mean()),donor_same_dominant=float((dom==dom[donor]).mean()))
    for z in range(len(qtile)):
        elig=lengthbin==z
        if not elig.any():
            nearest=np.min(abs(lengthbin-z));elig=abs(lengthbin-z)==nearest
        for j in range(2):qtile[z,j]=np.quantile(score[elig,:,j],Q)
    for kname,ok in [('all',size>0),('short',size<=50),('mid',(size>50)&(size<120)),('long',size>=120)]:
        p=score[ok,:,0].ravel();fake=score[ok,:,1].ravel()
        sampling_support=np.quantile(fake,[.1,.5,.9]);pband=(p>=sampling_support[0])&(p<=sampling_support[2])
        audit['selection_power'][kname]=dict(feeds=int(ok.sum()),AUC=separation(p,fake),within_half_accuracy=paired(p,fake),
             actual_quantiles=np.quantile(p,[.1,.5,.9]).tolist(),random_quantiles=sampling_support.tolist(),
             fraction_logged_in_random_central80=float(pband.mean()))
    k.with_columns(pl.Series('real_a',score[:,0,0]),pl.Series('real_b',score[:,1,0]),
            pl.Series('sham_a',score[donor,0,0]),pl.Series('sham_b',score[donor,1,0])).write_parquet(WORK/'training-modes.parquet')
    np.save(WORK/'quantiles.npy',qtile)
    (HERE/'selector.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('selector',audit,flush=True)

def augment(x,mode):
    out=np.empty((len(x),len(FEATURES)+1+len(INTER)),dtype='f4',order='F')
    out[:,:len(FEATURES)]=x
    fill(out,mode)
    return out

def fill(out,mode):
    col=len(FEATURES)
    if mode is None:
        out[:,col:]=0
        return
    out[:,col]=mode
    for j,f in enumerate(INTER):
        out[:,col+1+j]=mode*(out[:,FEATURES.index(f)]-.5)

def train(arm,device):
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:2])
    tm=time.perf_counter();meta=pl.read_parquet(WORK/'training-modes.parquet');T=int(meta['nrows'].sum())
    x=np.empty((T,len(FEATURES)+1+len(INTER)),dtype='f4',order='F');y=np.empty(T,'u1');group=np.empty(T,'u4')
    mode=np.empty(T,'f4');start=0;first=0
    for p,root in stages():
        h=pl.read_parquet(p).filter(pl.col('role')==2)
        xx=np.load(root.with_suffix('.x.npy'),mmap_mode='r');r=np.load(root.with_suffix('.examples.npz'))
        n=len(xx);sl=slice(start,start+n);g=r['g'];side=r['side']
        x[sl,:len(FEATURES)]=xx;y[sl]=r['y'];group[sl]=first+g
        mu=meta.slice(first,len(h));np.testing.assert_array_equal(mu['feed_id'],h['feed_id'])
        if arm!='ordinary':
            prefix='real' if arm=='real' else 'sham'
            mode[sl]=mu.select(prefix+'_a',prefix+'_b').to_numpy()[g,1-side]
        first+=len(h);start+=n
    assert first==len(meta) and start==T
    n=meta['nrows'].to_numpy();offs=np.r_[0,np.cumsum(n)[:-1]].astype('i8')
    np.testing.assert_array_equal(np.add.reduceat(y.astype('i4'),offs),meta['positives'])
    np.testing.assert_array_equal(group[offs],np.arange(len(meta)))
    fill(x,None if arm=='ordinary' else mode)
    weights=np.repeat((1./meta['positives'].to_numpy()).astype('f4'),n)
    source=Pool(x,label=y,group_id=group,group_weight=weights,thread_count=2)
    kwargs=dict(iterations=144,depth=7,learning_rate=.105,l2_leaf_reg=12,loss_function='QuerySoftMax',
         random_seed=666,border_count=32,random_strength=.3,allow_writing_files=False,thread_count=2,
         task_type=device,boosting_type='Plain',bootstrap_type='Bernoulli',subsample=.70,verbose=48)
    if device=='GPU':
        kwargs.update(devices='0',gpu_ram_part=.37,data_partition='DocParallel')
    print('fit',arm,source.num_row(),'labels',int(y.sum()),'slates',len(meta),flush=True)
    m=CatBoostRanker(**kwargs).fit(source)
    m.save_model(str(WORK/(arm+'.cbm')))
    results=dict(arm=arm,rows=T,positive_rows=int(y.sum()),feeds=first,features=FEATURES,
                 extra=['order',*INTER],seconds=time.perf_counter()-tm,parameters=kwargs)
    (HERE/(arm+'-fit.json')).write_text(json.dumps(results,indent=2)+'\n')
    print('fit complete',arm,round(results['seconds'],1),flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('action',choices=['selector','all',*ARMS]);cli.add_argument('--device',choices=['CPU','GPU'],default='GPU')
    a=cli.parse_args()
    if a.action=='selector':selector()
    elif a.action=='all':
        import subprocess,sys
        for arm in ARMS:
            subprocess.run([sys.executable,'-m',__package__+'.fit',arm,'--device',a.device],check=True)
    else:train(a.action,a.device)

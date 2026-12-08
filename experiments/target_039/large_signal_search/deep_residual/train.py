"""Pairwise residual learner with an immovable head and real within-slate decisions."""
import json
import time
import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

from .data import WORK,HERE,KEYS,PREPARED,source

SEED=47321
PAIRS=24
ARMS=('specialist','ordinary','without_geometry')


def matrix():
    consensus=pl.read_parquet(WORK/'consensus.parquet')
    keys=consensus.select(KEYS)
    plain=['category_id','f1','f2','f3','f4','f5','embedding_cosine','history_category_id_count','history_category_id_recency',
           'history_cosine_max','history_cosine_mean','feed_category_count',*[f'f{i}_feed_rank' for i in range(1,6)]]
    primary=source(PREPARED/'val'/'*.parquet',keys,plain)
    organic=source('/tmp/avito-organic-hard-choice/predictions.parquet',keys,['real','raw'])
    family=source('/tmp/avito-directed-choice-transfer/semantic-features.parquet',keys,['c0_prior','c0_average','c0_recent','c0_max','c1_prior','c1_average','c1_recent','c1_max'])
    geometry=pl.read_parquet(WORK/'geometry.parquet').sort(KEYS)
    assert keys.equals(geometry.select(KEYS).cast(keys.schema))
    base=pl.concat([primary,consensus.drop(*KEYS,'support'),organic.rename({'real':'organic','raw':'organic_cosine'}),family],how='horizontal')
    extra=geometry.drop(KEYS)
    forbidden={'target','slot','pos','position','order','feed_id','item_id','label'}
    assert not forbidden.intersection([*base.columns,*extra.columns])
    feature_names=[*base.columns,*extra.columns]
    assert len(feature_names)==len(set(feature_names))
    x=pl.concat([base,extra],how='horizontal').cast(pl.Float32).to_numpy(order='c')
    assert not np.isinf(x).any()
    return x,feature_names,len(base.columns),consensus['support'].to_numpy(),primary['category_id'].to_numpy(),primary['embedding_cosine'].fill_null(0.).to_numpy(),consensus['release_rank'].to_numpy()


def choose_negative(pool,p,cat,cos,rng):
    same=pool[cat[pool]==cat[p]]
    if len(same):pool=same
    choice=rng.choice(pool,size=min(6,len(pool)),replace=False)
    return choice[np.argmin(np.abs(cos[choice]-cos[p]))]


def pairs(data,feed_mask,support,rank,cat,cos,specialized):
    y=data['target'];st=data['starts'];sz=data['sizes']
    feedlist=np.flatnonzero(feed_mask[st])
    posids=[];negids=[];rng=np.random.default_rng(SEED)
    for j in feedlist:
        ids=np.arange(st[j],st[j]+sz[j],dtype='i4')
        pos=ids[y[ids]>0];neg=ids[y[ids]==0]
        dp=pos[support[pos]];dn=neg[support[neg]]
        if not len(pos) or not len(neg) or (not len(dp) and not len(dn)):continue
        shallow_positive=pos[~support[pos]]
        shallow_neg=neg[rank[neg]<=30]
        if not len(shallow_neg):shallow_neg=neg[~support[neg]]
        if specialized:
            for k in range(PAIRS):
                if len(dp) and (k%3!=0 or not len(shallow_positive) or not len(dn)):
                    a=rng.choice(dp)
                    pool=dn if (k%2==0 or not len(shallow_neg)) and len(dn) else shallow_neg
                    if not len(pool):pool=neg
                else:
                    a=rng.choice(shallow_positive);pool=dn
                b=choose_negative(pool,a,cat,cos,rng)
                posids.append(a);negids.append(b)
        else:
            # Uniform over all positive/negative pairs satisfying the same support constraint.
            weights=np.where(support[pos],len(neg),len(dn)).astype(float)
            sample=rng.choice(pos,size=PAIRS,p=weights/weights.sum())
            for a in sample:
                posids.append(a);negids.append(rng.choice(neg if support[a] else dn))
    a=np.asarray(posids,'i4');b=np.asarray(negids,'i4')
    f=data['feed']
    assert np.all(f[a]==f[b]) and np.all(support[a]|support[b]) and np.all(y[a]>0) and np.all(y[b]==0)
    assert np.all(np.unique(f[a],return_counts=True)[1]==PAIRS)
    return a,b


def train_model(x,context,gate,chosen,feat_count,name,path):
    a,b=chosen
    rows=np.unique(np.r_[a[gate[a]],b[gate[b]]])
    loc=np.full(len(gate),len(rows),dtype='i4');loc[rows]=np.arange(len(rows))
    apos=loc[a];bneg=loc[b];n=len(rows)
    aa=context['anchor'];margin=(aa[a]-aa[b]).astype(float)
    def obj(pred,ds):
        v=np.r_[pred,0.]
        error=expit(-(margin+v[apos]-v[bneg]))
        # Unit feed weight, across exactly PAIRS observations.
        grad=(np.bincount(bneg,weights=error,minlength=n+1)-np.bincount(apos,weights=error,minlength=n+1))[:-1]/PAIRS
        hw=error*(1.-error)
        hess=(np.bincount(bneg,weights=hw,minlength=n+1)+np.bincount(apos,weights=hw,minlength=n+1))[:-1]/PAIRS
        return grad,hess
    params=dict(objective=obj,num_threads=4,learning_rate=.055,num_leaves=9,max_depth=5,min_data_in_leaf=100,
                max_bin=63,lambda_l2=3.0,min_sum_hessian_in_leaf=.5,feature_pre_filter=False,deterministic=True,
                force_col_wise=True,seed=SEED,verbosity=-1)
    xx=x[rows,:feat_count]
    dataset=lgb.Dataset(xx,label=np.zeros(n,'f4'),free_raw_data=True)
    m=lgb.train(params,dataset,num_boost_round=72)
    m.save_model(str(path))
    out=np.zeros(len(gate),'f4')
    out[gate]=m.predict(x[gate,:feat_count],num_threads=4)
    counts={'pairs':len(a),'training_feeds':len(a)//PAIRS,'deep_labeled_rows':len(rows),'deep_positives':int(context['target'][rows].sum()),
            'pairs_deep_positive':int(gate[a].sum()),'pairs_shallow_positive':int((~gate[a]).sum()),'pairs_two_deep':int((gate[a]&gate[b]).sum())}
    print(name,counts,flush=True)
    return out,counts


def calibrate(pred,gate,ctx,only_gate=False):
    include=ctx['cal'];rows=include&gate
    mean=float(pred[rows].mean());scale=float(max(pred[rows].std(),1e-4))
    cov=np.stack([gate*(pred-mean)/scale,gate],axis=1)[include].astype(float)
    anchor=ctx['anchor'][include].astype(float)
    y=ctx['target'][include].astype(float)
    f=ctx['feed'][include];st=np.r_[0,np.flatnonzero(np.diff(f))+1];sz=np.diff(np.r_[st,len(f)])
    y/=np.repeat(np.add.reduceat(y,st),sz)
    def loss(w):
        z=anchor+cov@w;z-=np.repeat(np.maximum.reduceat(z,st),sz)
        p=np.exp(z);p/=np.repeat(np.add.reduceat(p,st),sz)
        return -y@np.log(p.clip(1e-100))/len(st)+.008*(w@w),cov.T@(p-y)/len(st)+.016*w
    result=minimize(loss,[0.,0.],jac=True,method='L-BFGS-B',bounds=[(0.,0. if only_gate else 3.),(-2.,2.)])
    assert result.success
    return dict(slope=float(result.x[0]),offset=float(result.x[1]),mean=mean,scale=scale)


def main():
    x,names,common,gate,cat,cos,rank=matrix()
    with np.load(WORK/'context.npz') as pack:d={k:pack[k] for k in pack.files}
    record={'features':names,'base_feature_count':common,'protocol':'Original base and calibration are frozen before later waves; gate calibration uses listwise logloss.', 'stages':{}}
    weights={};out={}
    for stage,feeds in [('nested',d['inner']),('refit',d['eligible'])]:
        selected={k:pairs(d,feeds,gate,rank,cat,cos,k=='specialist') for k in ('specialist','ordinary')}
        np.testing.assert_array_equal(np.unique(d['feed'][selected['specialist'][0]]),np.unique(d['feed'][selected['ordinary'][0]]))
        summary={}
        for name in ARMS:
            tick=time.monotonic()
            k='ordinary' if name=='ordinary' else 'specialist'
            pred,summary[name]=train_model(x,d,gate,selected[k],common if name=='without_geometry' else len(names),
                                           name,WORK/f'{stage}-{name}.txt')
            if stage=='nested':
                weights[name]=calibrate(pred,gate,d)
                # Store honest later-OOF scores for the calibration diagnostic.
                out['nested_'+name]=pred
            else:out[name]=pred
            print(stage,name,round(time.monotonic()-tick,2),flush=True)
        record['stages'][stage]=summary
    weights['gate']=calibrate(np.zeros(len(gate),'f4'),gate,d,only_gate=True)
    out['gate']=np.zeros(len(gate),'f4')
    record['weights']=weights
    path=WORK/'outputs.npz';np.savez(path,**out)
    (HERE/'training.json').write_text(json.dumps(record,indent=2)+'\n')
    print(weights,flush=True)


if __name__=='__main__':main()

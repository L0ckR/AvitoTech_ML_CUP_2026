import argparse
import json
from pathlib import Path
import time

import numpy as np
import polars as pl
from scipy.special import ndtri
from experiments.target_039.retrieval.measure import (
    FIT_END, KEYS, R02, TUNE_END, VAL, fit_logit, load_scores,load_vectors, ordinal, per_feed_ndcg,
)
from experiments.neural_fulltrain_20261117.compare import paired_bootstrap
from experiments.target_039.user_state_transition.regression import features, tangent

CAND='item_id__embedding_idx'
HIST='history__item_id__embedding_idx'
U='user_embedding'
ARMS={'angles':(0,1,2,3),'older':(0,1,2,3,5),'latest':(0,1,2,3,4)}


def unit(x):
    norm=np.linalg.norm(x,axis=-1,keepdims=True)
    return np.divide(x,norm,out=np.zeros_like(x),where=norm>0)


def vectors(indices,mem):
    idx=np.asarray(indices,dtype=int)
    if not ((idx>=-1)&(idx<len(mem))).all():
        raise ValueError('Unexpected vector index')
    result=np.zeros((len(idx),128),dtype=np.float32)
    result[idx>=0]=mem[idx[idx>=0]].astype(np.float32)
    return unit(result)


def state_scores(row, candidates, vectors, model):
    prepared = features(row[U], row[HIST], vectors)
    if prepared is None:
        return None
    reference, newest_tangent, raw = prepared
    principal = ((raw - model['mean']) @ model['basis']) / model['scale']
    with_intercept = np.r_[principal, 1.]
    learned = model['alpha'] * newest_tangent + with_intercept @ model['learned']
    shuffled = model['alpha'] * newest_tangent + with_intercept @ model['shuffled']
    directions = unit(tangent(np.stack([learned, shuffled]), reference))
    return candidates @ directions.T


def score_rows(trained):
    raw=pl.scan_parquet(sorted((VAL/'impressions').glob('*.parquet'))).select(
        'feed_id','user_id','timestamp',U,CAND,pl.col(HIST).list.head(40),'item_id','target').sort('feed_id').collect()
    mem=load_vectors(VAL)
    active=[]
    packed=[]
    extra = 2 if trained is not None else 0
    for row in raw.iter_rows(named=True):
        u=unit(np.asarray(row[U],dtype=np.float32))
        c=vectors(row[CAND],mem)
        h=vectors(row[HIST],mem)
        size=len(c)
        usable=(np.linalg.norm(u)>0 and len(h)==40 and (np.linalg.norm(h[:8],axis=1)>0).sum()>=4
                and (np.linalg.norm(h[32:40],axis=1)>0).sum()>=4)
        if usable:
            old=c@u
            centers=unit(np.stack((h[:8].mean(axis=0),h[32:40].mean(axis=0))))
            tangents=centers-(centers@u)[:,None]*u[None,:]
            usable=np.all(np.linalg.norm(tangents,axis=1)>1e-5)
        if usable:
            raw_angles=c@centers.T
            directional=c@unit(tangents).T
            learned = state_scores(row, c, mem, trained) if trained is not None else None
            usable = trained is None or learned is not None
            if usable:
                parts = (old, raw_angles, directional) if learned is None else (old, raw_angles, directional, learned)
                packed.append(np.column_stack(parts))
        if not usable:
            packed.append(np.zeros((size, 5 + extra), dtype=np.float32))
        active.append(usable)
    mat=np.concatenate(packed,axis=0)
    indexed=(raw.select('feed_id','item_id','target','timestamp','user_id').with_columns(pl.Series('active',np.asarray(active,dtype=bool)))
             .explode('item_id','target').with_columns(*[pl.Series(f'f{i}',col) for i,col in enumerate(mat.T)]).sort(KEYS))
    if indexed.height!=1389971 or indexed.select(pl.struct(KEYS).n_unique()).item()!=indexed.height:
        raise ValueError('Original raw randomization keys changed')
    return indexed


def design(frame,fit):
    feed,item=(frame[k].to_numpy() for k in KEYS)
    ids,starts,counts=np.unique(feed,return_index=True,return_counts=True)
    active=frame['active'].to_numpy()
    ranks=load_scores(frame,fit)
    rank=np.column_stack([ordinal(feed,item,v) for v in ranks.T]).mean(axis=1)
    base=ordinal(feed,item,rank)
    ref=ndtri((rank-.5)/np.repeat(counts,counts))
    dense=frame.select(pl.col('^f[0-9]+$')).to_numpy().astype(np.float64)
    dense-=np.repeat(np.add.reduceat(dense,starts,axis=0)/counts[:,None],counts,axis=0)
    return np.column_stack((ref,dense)),base,starts,counts,active


def evaluate(output, trained=None):
    begin=time.monotonic()
    rows=score_rows(trained)
    fit=rows.filter(pl.col('timestamp')<=FIT_END)
    held=rows.filter(pl.col('timestamp')>FIT_END)
    x_fit,_,_,_,supported_fit=design(fit,True)
    x,base,starts,counts,supported=design(held,False)
    fit_feed=fit['feed_id'].to_numpy()[supported_fit]
    selected_fit=fit['target'].to_numpy()[supported_fit]
    fit_users=len(np.unique(fit_feed))
    _,train_starts,train_counts=np.unique(fit_feed,return_index=True,return_counts=True)
    scaling=np.maximum(.05,x_fit[supported_fit].std(axis=0))
    x_fit/=scaling
    x/=scaling
    archive=pl.read_parquet(R02/'ensemble-validation.parquet').sort(KEYS)
    if not archive.select(*KEYS,'target').equals(held.select(*KEYS,'target')):
        raise ValueError('Held candidates or labels differ from official r02')
    np.testing.assert_array_equal(archive['score'],base)
    f,i,y,t,u=(held[k].to_numpy() for k in (*KEYS,'target','timestamp','user_id'))
    scores={'r02':per_feed_ndcg(f,y,base)[1]}
    parameters={}
    arms = ARMS if trained is None else {
        'latest': ARMS['latest'], 'learned': (0,1,2,3,6), 'shuffled': (0,1,2,3,7),
    }
    for name,cols in arms.items():
        w=fit_logit(x_fit[supported_fit][:,cols],train_starts,train_counts,selected_fit)
        if not np.isfinite(w).all() or w[0]<=0:
            raise ValueError('Nonmonotonic or nonfinite baseline')
        parameters[name]=w.tolist()
        raw=x[:,cols]@w
        raw[~supported]=base[~supported]
        scores[name]=per_feed_ndcg(f,y,ordinal(f,i,raw))[1]
    spread=np.where(u[starts]>0,u[starts],-f[starts].astype(np.int64)-1)
    early=t[starts]<=TUNE_END
    result={'fit_supported_feeds':fit_users,'parameters':parameters,'elapsed_s':time.monotonic()-begin}
    contrasts = [('latest','older'),('latest','angles'),('latest','r02'),('older','r02')] if trained is None else [
        ('learned','shuffled'),('learned','latest'),('learned','r02'),('shuffled','r02'),
    ]
    for split,which in [('early',early),('late',~early)]:
        result[split]={'ndcg':{k:float(v[which].mean()) for k,v in scores.items()},
                       'supported_feeds':int((which & supported[starts]).sum()),
                       'paired':{f'{a}_vs_{b}':paired_bootstrap((scores[a]-scores[b])[which],spread[which])
                                 for a,b in contrasts}}
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description='Evaluate legal user-state directions on fixed randomized windows')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--state-model', type=Path)
    args = parser.parse_args()
    if args.state_model is None:
        evaluate(args.output)
    else:
        with np.load(args.state_model, allow_pickle=False) as model:
            evaluate(args.output, dict(model))

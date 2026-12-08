"""Distill item-specific organic action excess above comparable available inventory into catalogue vectors."""
from pathlib import Path
import json
import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.special import expit
from .source import HERE,WORK,SUMS
from ..market.graph import RAW_TRAIN,RAW_VAL,embeddings

ARMS={'general':('matched_type','expected_type'),'real':('matched_actual','expected_actual'),'shuffled':('matched_permuted','expected_actual')}
CONFIG=dict(objective='cross_entropy',learning_rate=.065,num_leaves=31,min_data_in_leaf=300,max_bin=63,lambda_l2=8,
            max_cat_to_onehot=8,num_threads=6,verbosity=-1,deterministic=True,force_col_wise=True,seed=190141)
ROUNDS=115


class Catalogue:
    def __init__(self):
        self.data={k:np.load(WORK/f'{k}.npy',mmap_mode='r') for k in [*SUMS,'id','cat','ix']}
    def get(self,k,rows,period):
        if period==2:return self.data[k][0,rows].astype(np.float64)+self.data[k][1,rows]
        return self.data[k][period,rows].astype(np.float64)
    def positions(self,items):
        ids=self.data['id'];ix=np.searchsorted(ids,items).clip(max=len(ids)-1)
        return ix,ids[ix]==items


def indices(cat,period):
    if period!=0:
        return cat.data['ix']
    file=WORK/'early_index.npy'
    if not file.exists():
        ids=cat.data['id']
        reverse=np.full(int(ids[-1])+1,-1,np.int32)
        reverse[ids]=np.arange(len(ids),dtype=np.int32)
        early=np.full(len(ids),-1,np.int32)
        for src in sorted((WORK/'partials').glob('*.parquet')):
            part=pl.read_parquet(src,columns=['period','id','ix']).filter(pl.col('period')==0)
            np.maximum.at(early,reverse[part['id'].to_numpy()],part['ix'].to_numpy())
        np.save(file,early)
    return np.load(file,mmap_mode='r')


def sampled(cat,period,cap,seed):
    # All probability weights depend exclusively on generic all-source event and exposure support.
    weights=np.zeros(len(cat.data['id']),np.float32)
    available=indices(cat,period)
    for a in range(0,len(weights),500000):
        z=slice(a,a+500000)
        weights[z]=np.where(available[z]>=0,cat.get('matched_type',z,period)+cat.get('expected_type',z,period),0)
    p=np.minimum(1,cap*weights/weights.sum(dtype=np.float64));rng=np.random.default_rng(seed)
    idx=np.flatnonzero(rng.random(len(weights),dtype=np.float32)<p)
    return idx,p[idx]


def vectors(root,idx,cat):
    emb=embeddings(root)
    out=np.empty((len(idx),130),np.float32)
    for a in range(0,len(idx),16384):
        s=slice(a,a+16384);sub=idx[s]
        z=emb[sub.clip(0)].astype(np.float32);z[sub<0]=0
        norm=np.linalg.norm(z,axis=1)
        out[s,0]=cat[s];out[s,1]=np.log1p(norm);out[s,2:]=z/np.maximum(norm[:,None],1e-6)
    return out


def train(cat,period):
    name='early' if period==0 else 'full'
    files={arm:WORK/f'{name}_{arm}.txt' for arm in ARMS}
    if all(p.exists() for p in files.values()):
        return {arm:lgb.Booster(model_file=str(p)) for arm,p in files.items()}
    ids,p=sampled(cat,period,1_250_000,871143)
    x=vectors(RAW_TRAIN,indices(cat,period)[ids],cat.data['cat'][ids])
    models={}
    for arm,(obs,expect) in ARMS.items():
        if files[arm].exists():
            models[arm]=lgb.Booster(model_file=str(files[arm]));continue
        y=cat.get(obs,ids,period);e=cat.get(expect,ids,period)
        ok=(y+e)>0; yy=(y[ok]/(y[ok]+e[ok])).astype(np.float32)
        w=((y[ok]+e[ok])/p[ok]).astype(np.float32);w/=w.mean()
        model=lgb.train(CONFIG,lgb.Dataset(x[ok],label=yy,weight=w,categorical_feature=[0]),num_boost_round=ROUNDS)
        model.save_model(str(files[arm]));models[arm]=model
        print('Fitted',name,arm,'on unique item IDs',int(ok.sum()),flush=True)
    return models


def predict(models,root,item_index,category):
    # Compute just once through shared listing vectors per split.
    keys=np.column_stack((item_index,category))
    unique,inverse=np.unique(keys,axis=0,return_inverse=True)
    xx=vectors(root,unique[:,0],unique[:,1])
    return {k:m.predict(xx,raw_score=True,num_threads=6)[inverse].astype(np.float32) for k,m in models.items()}


def test_future(cat,models):
    ids,p=sampled(cat,1,300000,441823)
    score=predict(models,RAW_TRAIN,cat.data['ix'][ids],cat.data['cat'][ids])
    early_support=cat.get('hist',ids,0)+cat.get('shows',ids,0)
    out={}
    prior_inventory=cat.get('shows',ids,0)>0
    later_inventory=cat.get('shows',ids,1)>0
    later_history=cat.get('type1',ids,1)>0
    for tag,m in [('all',np.ones(len(ids),bool)),('new_ids',early_support==0),('seen_ids',early_support>0),
                  ('seen_exposed_in_both_periods',prior_inventory&later_inventory),
                  ('later_both_exposed_and_chosen',later_inventory&later_history)]:
        y=cat.get('matched_actual',ids,1)[m]/p[m];e=cat.get('expected_actual',ids,1)[m]/p[m]
        n=y+e;out[tag]={'sampled_ids':int(m.sum()),'observed_estimate':float(y.sum()),'exposure_estimate':float(e.sum())}
        for k,v in score.items():
            z=v[m].astype(float)
            out[tag][k+'_observed_vs_inventory_NLL']=float((n@np.logaddexp(0.,z)-y@z)/n.sum())
        out[tag]['true_minus_shuffled_NLL']=out[tag]['real_observed_vs_inventory_NLL']-out[tag]['shuffled_observed_vs_inventory_NLL']
    (HERE/'forward_dense.json').write_text(json.dumps(out,indent=2)+'\n');print('Independent users and new IDs:',out,flush=True)
    return out


if __name__=='__main__':
    catalog=Catalogue()
    test_future(catalog,train(catalog,0))
    train(catalog,2)

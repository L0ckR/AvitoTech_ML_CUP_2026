"""Fit a residual model on earlier randomized slates with buyer-group cross-fitting."""
import json
from types import SimpleNamespace
import numpy as np
import polars as pl
import lightgbm as lgb

from .. import validation
from ..fdx_pilot import blend, verify
from . import scores

FROZEN = scores.PARENTS
AUX = ['neighbourhood', 'e125-density','reference-inputs/adapter-features',
       'trajectory/causal-65536/encoder192/step-6336','reference-inputs/policy-teacher']


def features(split):
    table,rowfeed,keys,raw=scores.data(split)
    keyframe=pl.DataFrame(keys,schema=validation.KEYS,orient='row')
    idx=table['cand_off'].to_numpy().astype('i8')
    sizes=table['M'].to_numpy().astype('i8')
    arrays={}
    for i, (name,s) in enumerate(raw.items()):
        mean=np.add.reduceat(s.astype('d'),idx)/sizes
        centered=s-mean[rowfeed]
        sd=np.sqrt(np.add.reduceat(centered**2,idx)/sizes)
        arrays['z_'+name]=(centered/np.maximum(sd[rowfeed],1e-6)).astype('f')
        arrays['margin_'+name]=(np.maximum.reduceat(s,idx)[rowfeed]-s).astype('f')
        arrays['percentile_'+name]=(blend.midrank(s,rowfeed)/sizes[rowfeed]).astype('f')
        if name in ['fdx', 'teacher1', 'teacher2', 'graph', 'small','r02']:
            arrays['sd_'+name]=sd[rowfeed].astype('f')
    arrays['history_n']=table['H'].to_numpy()[rowfeed]
    arrays['cand_n']=sizes[rowfeed]
    arrays['known_user']=(table['user_id'].to_numpy()[rowfeed]>0).astype('f')
    for name in ['f1','f2','f3','f4','f5','category_id']:
        s=np.load(blend.FLAT/split/f'cand_{name}.npy',allow_pickle=False)
        arrays[name]=s
        if name!='category_id':
            arrays['pct_'+name]=blend.midrank(s,rowfeed)/sizes[rowfeed]
    for folder in AUX:
        path=blend.CACHE/folder/f'{split}.parquet'
        aux=pl.read_parquet(path)
        if len(aux)!=len(keys): raise ValueError(f'Incomplete auxiliary input {path}')
        aligned=keyframe.join(aux,on=validation.KEYS,how='left',validate='1:1',maintain_order='left')
        if aligned.null_count().sum_horizontal().item()>0: raise ValueError(f'Missing values from {path}')
        for name in aux.columns:
            if name not in validation.KEYS:
                arrays[name]=aligned[name].to_numpy()
    prior=np.load(blend.CACHE/'reference-inputs/prior-audience'/f'{split}.npy')
    for i in range(prior.shape[1]): arrays[f'prior_{i}']=prior[:,i]
    initial=(.7*arrays['z_fdx']+.15*arrays['z_teacher1']+.15*arrays['z_teacher2']).astype('f')
    arrays['base_z']=initial
    matrix=np.column_stack(list(arrays.values())).astype(np.float32,copy=False)
    if not np.isfinite(matrix).all():
        raise ValueError('Nonfinite feature')
    return table, rowfeed, keys, matrix, list(arrays), initial


def train(matrix, initial, y, sizes, fit, names, objective):
    rows=np.repeat(fit,sizes)
    params=dict(objective='lambdarank',learning_rate=.04,num_leaves=9,max_depth=4,
                min_data_in_leaf=650,min_sum_hessian_in_leaf=5,feature_fraction=.8,lambda_l2=15,
                verbosity=-1,num_threads=3,force_col_wise=True,deterministic=True,seed=7737,
                lambdarank_truncation_level=18)
    args=dict(label=y[rows],group=sizes[fit],init_score=initial[rows])
    if objective=='listnet':
        cnt=sizes[fit]
        rf=np.repeat(np.arange(len(cnt)),cnt)
        starts=np.cumsum(cnt)-cnt
        ys=y[rows].astype('d')
        positive=np.add.reduceat(ys,starts)
        gain=(1/np.log2(2+np.arange(int(positive.max())))).cumsum()
        weight=np.where(positive>0,1/gain[np.maximum(positive.astype(int)-1,0)],0)
        def obj(pred, _dataset):
            ex=np.exp(pred-np.maximum.reduceat(pred,starts)[rf])
            probs=ex/np.add.reduceat(ex,starts)[rf]
            grad=weight[rf]*(probs*positive[rf]-ys)
            hess=weight[rf]*positive[rf]*probs*(1-probs)
            return grad,np.maximum(hess,1e-7)
        params['objective']=obj
    ds=lgb.Dataset(matrix[rows],feature_name=names,**args)
    return lgb.train(params,ds,num_boost_round=80)


def main():
    table,rowfeed,keys,x,names,initial=features('val')
    labels=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),table,rowfeed,keys)
    y=labels['target'].to_numpy(); sizes=table['M'].to_numpy().astype('i8')
    masks=blend.wave_masks(table)
    test_users=pl.read_parquet(blend.FLAT/'test/feeds.parquet',columns=['user_id'])['user_id'].to_numpy()
    user=table['user_id'].to_numpy()
    fit=masks['calibration'] & ~np.isin(user,test_users[test_users>0])
    print('fit feeds',int(fit.sum()),'features',len(names),flush=True)
    early=masks['early']; erow=early[rowfeed]
    ones=np.ones(early.sum(),dtype=bool)
    grid={}
    models={}
    for obj in ['lambdarank','listnet']:
        model=train(x,initial,y,sizes,fit,names,obj)
        models[obj]=model
        for n in [20,80]:
            res=model.predict(x[erow],num_iteration=n,num_threads=3).astype('f')
            for weight in [0,.5,1.0,2.0]:
                pred=initial[erow]+weight*res
                grid[obj,n,weight]=float(scores.pack(pred,y[erow],table.filter(early),ones).mean())
    selected=max(grid,key=grid.get)
    obj,n,weight=selected
    output=initial+weight*models[obj].predict(x,num_iteration=n,num_threads=3).astype('f')
    # Calibration labels may be used for their own folds only through predictions from other buyers.
    groups=np.where(user>0,user,-1-table['feed_id'].to_numpy().astype('i8'))
    buckets=pl.Series(groups).hash(923).to_numpy()%4
    for fold in range(4):
        hold=fit & (buckets==fold)
        mf=train(x,initial,y,sizes,fit & ~hold,names,obj)
        r=hold[rowfeed]
        output[r]=initial[r]+weight*mf.predict(x[r],num_iteration=n,num_threads=3).astype('f')
    scores.save('residual','val',output,keys)
    waves, signature=scores.official_report(labels,output,table,rowfeed,masks)
    raw_waves= {k:float(scores.pack(initial,y,table,m).mean()) for k,m in masks.items()}
    models[obj].save_model(str(scores.OUT/'residual-tree.txt'),num_iteration=n)
    del x, keys, rowfeed, initial
    _,_,keys,xt,names_test,init_test=features('test')
    assert names_test==names
    pred=init_test+weight*models[obj].predict(xt,num_iteration=n,num_threads=3).astype('f')
    receipt=scores.save('residual','test',pred,keys)
    m=dict(selected=selected,fit_feeds=int(fit.sum()),features=names,early_grid={str(k):v for k,v in grid.items()},
           calibration_folds=4,base=raw_waves,waves=waves,official=signature,test=receipt)
    (scores.OUT/'residual.json').write_text(json.dumps(m,indent=2)+'\n')
    print(selected,waves,flush=True)

if __name__=='__main__': main()

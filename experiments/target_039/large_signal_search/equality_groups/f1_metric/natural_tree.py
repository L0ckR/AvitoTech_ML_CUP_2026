"""Strengthen the tree comparator with naturally drawn exposed negatives and old-user calibration."""
import json
import numpy as np
import polars as pl
import lightgbm as lgb
from scipy.optimize import minimize
from scipy.stats import rankdata
from .prepare import HERE,WORK,LOW,HIGH,CUT
from .slates import key
from .train import pair_features
from ...market.graph import ROSTER,RAW_TRAIN,embeddings
from ...recovered_query.model import lookup


def main():
    z=np.load(WORK/'data.npz');vec=z['vec'];tr=z['train'];te=z['test'];u=z['train_user'];uni,idx=np.unique(u,return_index=True)
    zz=np.load(WORK/'slate_pairs.npz');ev=zz['pairs'];evy=zz['y'];esize=zz['sizes']; ecross=zz['cross']
    held={key(x) for x in vec[np.unique(te)]}
    held.update(key(x) for x in ev[:,128:]);held.update(key(x) for x in ev[:,:128])
    files=list(json.loads(ROSTER.read_text()).values());rng=np.random.default_rng(3001)
    permitted=rng.permutation(len(uni))[:43000]
    ixu={uni[j]:idx[j] for j in permitted};users=pl.Series(np.array(list(ixu)))
    p=(pl.scan_parquet(files).filter((pl.col('timestamp')<CUT)&pl.col('user_id').is_in(users.implode())).select('user_id','timestamp','feed_id','item_id',
      'item_id__embedding_idx','category_id','f1','f2','f3').sort('timestamp','feed_id').unique('user_id',keep='first').collect())
    mem=embeddings(RAW_TRAIN);X=[];Y=[];G=[];U=[]
    for row in p.iter_rows(named=True):
        j=ixu[row['user_id']]
        q=lookup(mem,np.asarray(row['item_id__embedding_idx'],int));keys=[key(v) for v in q]
        def one(x):
            k=key(vec[x]);m=[z for z,l in enumerate(keys) if l==k];return m[0] if len(m)==1 else None
        a,b=one(tr[j,0]),one(tr[j,1])
        if a is None or b is None:continue
        f1,f2,f3,cat=(np.asarray(row[k]) for k in ['f1','f2','f3','category_id'])
        cand=np.flatnonzero((f1>LOW)&(f1<HIGH)&(f3==f3[b])&(f2==f2[b])&(cat==cat[b])&(f1!=f1[a]))
        neg=[k for k in rng.permutation(cand) if k!=a and keys[k] not in held and np.any(q[k])][:5]
        if not neg or keys[a] in held or keys[b] in held:continue
        idx0=[b]+neg; X.append(np.column_stack((np.broadcast_to(q[a],(len(idx0),128)),q[idx0])));Y.extend([1]+[0]*len(neg));G.append(len(idx0));U.append(row['user_id'])
    group=np.array(G);uu=np.array(U);xx=np.vstack(X);y=np.array(Y);cal=(uu%7)==3
    rep=np.repeat(cal,group);x=pair_features(xx[:,:128],xx[:,128:],True)
    model=lgb.train(dict(objective='lambdarank',lambdarank_truncation_level=6,learning_rate=.055,num_leaves=31,min_data_in_leaf=80,lambda_l2=3,
        max_bin=63,num_threads=3,deterministic=True,force_col_wise=True,feature_fraction=.85,verbosity=-1,seed=442),
        lgb.Dataset(x[~rep],label=y[~rep],group=group[~cal]),num_boost_round=220)
    model.save_model(str(WORK/'tree_natural.txt'))
    trscore=model.predict(x[rep],num_threads=3)
    pred=np.column_stack((trscore,(xx[rep,:128]*xx[rep,128:]).sum(1)))
    def calibrate(j):
        size=group[cal];off=np.r_[0,np.cumsum(size)[:-1]];positive=y[rep]
        def fun(w):
            raw=pred[:,j]@w;ex=np.exp(raw-np.repeat(np.maximum.reduceat(raw,off),size));p=ex/np.repeat(np.add.reduceat(ex,off),size)
            return -positive@np.log(p.clip(1e-15))/len(size)+.0005*w@w,pred[:,j].T@(p-positive)/len(size)+.001*w
        fit=minimize(fun,np.ones(len(j)),method='L-BFGS-B',jac=True);assert fit.success;return fit.x
    weights=calibrate([0,1]); ets=model.predict(pair_features(ev[:,:128],ev[:,128:],True),num_threads=3)
    es=np.column_stack((ets,(ev[:,:128]*ev[:,128:]).sum(1)))@weights
    result={}
    for name,val in [('natural_tree',ets),('natural_tree_with_cosine',es)]:
        au=[];top=[]
        for a,b in zip(np.r_[0,np.cumsum(esize)[:-1]],np.cumsum(esize)):
            target=evy[a:b];s=val[a:b];n=target.sum();ng=len(s)-n;au.append((rankdata(s)[target].sum()-n*(n+1)/2)/(n*ng));top.append(np.mean(target[s==s.max()]))
        result[name]={l:dict(auc=float(np.mean(np.array(au)[m])),top1=float(np.mean(np.array(top)[m]))) for l,m in [('all',np.ones(len(au),bool)),('different_f2',ecross),('same_f2',~ecross)]}
    out=dict(train_queries=int((~cal).sum()),calibration_queries=int(cal.sum()),labeled_pairs=len(y),embedding_coordinate_signatures_excluded=len(held),calibration=weights.tolist(),evaluation=result)
    (HERE/'natural_tree.json').write_text(json.dumps(out,indent=2)+'\n');print(out)

if __name__=='__main__':main()

"""Fit the logged versus shuffled order density ratio and use it to select source slates."""
import gc
import json

import lightgbm as lgb
import numba as nb
import numpy as np
from avito_ranker.data.flatten import read_flat
from scipy.stats import rankdata

from ..dec04_readout.ridge import score,zscore
from ..dec04_stack import scores
from ..dec05_global_panel.train import CONFIG,ROUNDS
from ..dec05_gradient.select import buyer_fold
from ..dec05_history_choice.evaluate import teacher_members
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_expand.panel import digest
from ..dec05_student_stale_category.infer import OUT as STALE
from ..fdx_pilot import blend
from .fit import source
from .offset_pool import exposure
from .trees import matrix,OUT

DEST=OUT/"shuffled-policy"
SEED=18513


@nb.njit
def summaries(n,pos,cat,features,shuffle):
    np.random.seed(SEED+shuffle)
    out=np.empty((len(n),features.shape[1]*3+4),np.float32)
    start=0
    for i,m in enumerate(n):
        order=np.argsort(pos[start:start+m])
        if shuffle:order=order[np.random.permutation(m)]
        order+=start
        out[i,0]=np.log1p(m)
        out[i,1]=1-m/max(1,np.max(pos[start:start+m])+1)
        same=0
        for j in range(1,m):same+=cat[order[j]]==cat[order[j-1]]
        out[i,2]=same/max(1,m-1)
        out[i,3]=len(np.unique(cat[order[:min(8,m)]]))
        for d in range(features.shape[1]):
            f=features[order,d]
            avg=f.mean()
            std=max(1e-5,np.sqrt(np.mean((f-avg)**2)))
            v=(f-avg)/std
            k=max(1,min(10,m//4))
            c=3*d+4
            out[i,c]=np.sum(v[:k])/k
            out[i,c+1]=np.sum(v*np.arange(m))/max(1,m**1.5)
            out[i,c+2]=np.abs(v[1:]-v[:-1]).sum()/max(1,m-1)
        start+=m
    return out


def posterior(n,tab,pos,cat,features,role,old):
    fold=buyer_fold(tab["user_id"].to_numpy(),tab["feed_id"].to_numpy(),4)
    actual=summaries(n,pos,cat,features,0)
    null=[summaries(n,pos,cat,features,k) for k in (1,2)]
    pred=np.full((2,len(n)),np.nan,"f8")
    cell=np.digitize(n,[12,25,50,80,120,190,250])*5+np.digitize(actual[:,1],[.01,.05,.15,.4])
    p=np.zeros(len(n),"f8")
    for k in range(4):
        a=(role==0)&(fold!=k)
        b=fold==k
        x=np.concatenate([q[a] for q in (actual,*null)])
        y=np.repeat([1,0,0],a.sum())
        weight=np.where(y==1,1.,.5)
        fit=lgb.Dataset(x,label=y,weight=weight)
        m=lgb.train(dict(objective="binary",num_leaves=15,min_data_in_leaf=200,learning_rate=.07,
                         lambda_l2=10,verbosity=-1,num_threads=2,deterministic=True,force_col_wise=True,seed=SEED),
                    fit,num_boost_round=65)
        for j,q in enumerate((actual,null[0])):pred[j,b]=m.predict(q[b],num_threads=2)
        # The conditional randomization keeps the gaps of the source slate.
        # Estimate their exploration prior from training buyers alone.
        for c in np.unique(cell[b]):
            matched=a&(cell==c)
            pi=(old[matched].sum()+100*old[a].mean())/(matched.sum()+100)
            use=b&(cell==c)
            pc=pred[0,use].clip(.01,.99)
            p[use]=np.clip(pi*(1-pc)/pc,0,1)
    h=role==1
    rank=rankdata(np.r_[pred[0,h],pred[1,h]])
    m=h.sum()
    diag={"known_positive":"recorded order","known_negative":"independent uniform permutation within the same slate",
          "auc_on_later_buyers_logged_vs_shuffle":float((rank[:m].sum()-m*(m+1)/2)/m**2),
          "mean_old":float(old.mean()),"mean_ratio_estimate":float(p.mean()),"pearson":float(np.corrcoef(old,p)[0,1])}
    if not np.isfinite(p).all():raise ValueError("Invalid source policy probabilities")
    return p,diag


def main():
    DEST.mkdir(exist_ok=True,parents=True)
    tab,raw,y,role,old,canonical=source()
    x,n,native,names,rows=matrix("train",tab,raw)
    g=np.repeat(np.arange(len(n)),n)
    pos=read_flat("train","cand_pos")[rows]
    cat=x[:,names.index("category")].astype("i4")
    inputs=np.nan_to_num(np.column_stack((x[:,:5],*[raw[i] for i in (0,1,2,5)])),nan=0.,posinf=0.,neginf=0.)
    p,diag=posterior(n,tab,pos,cat,inputs,role,old)
    rec={"source":canonical["split"],"detector":diag,"fixed_share":.125,"source_control":{},"panels":{}}
    np.savez(DEST/"probability.npz",feeds=tab["feed_id"].to_numpy(),old=old,estimate=p)
    gc.collect()
    ts=tab["timestamp"].to_numpy()
    cell=((ts-ts.min())//172800*512+n)*4+np.digitize(tab["H"].to_numpy(),[1,8,64])
    rng=np.random.default_rng(SEED+9)
    uniform=rng.choice(np.flatnonzero(role==0),16384,replace=False)
    codes,quota=np.unique(cell[uniform],return_counts=True)
    priority=-np.log(-np.log(rng.uniform(size=len(n))))
    fix=exposure(tab,role,old,n,n.cumsum()-n,g)
    models={}
    original=lgb.Booster(model_file=str(OUT/"residual.lgb"))
    for arm,prob in (("uniform",None),("old",old),("ratio",p)):
        if prob is None:ids=np.sort(uniform)
        else:
            ids=[]
            key=priority+np.log(.075+prob**2)
            for c,q in zip(codes,quota,strict=True):
                ix=np.flatnonzero((role==0)&(cell==c))
                ids.append(ix[np.argsort(-key[ix])[:q]])
            ids=np.sort(np.concatenate(ids))
        np.testing.assert_array_equal(np.sort(cell[ids]),np.sort(cell[uniform]))
        use=np.zeros(len(n),bool);use[ids]=True
        rr=use[g]; path=DEST/f"{arm}.lgb"
        rec["panels"][arm]={"feeds":len(ids),"rows":int(n[ids].sum()),"feed_sha":digest(tab["feed_id"].to_numpy()[ids]),
                            "mean_old":float(old[ids].mean()),"mean_new":float(p[ids].mean())}
        if not path.exists():
            ds=lgb.Dataset(x[rr],group=n[ids],label=y[rr],init_score=(native+fix)[rr],feature_name=names)
            model=lgb.train(CONFIG,ds,num_boost_round=ROUNDS)
            tmp=path.with_suffix(".pending");model.save_model(tmp);tmp.replace(path)
            del ds
        models[arm]=lgb.Booster(model_file=str(path))
        held=role==1; hh=held[g]
        obs=score(n[held],y[hh],native[hh]+models[arm].predict(x[hh],num_threads=2))
        rec["source_control"][arm]={"all":float(obs.mean()),"high_old":float(obs[old[held]>=.8].mean())}
        print(arm,rec["panels"][arm],rec["source_control"][arm],flush=True)
    del x,inputs,raw,g,rr,fix
    gc.collect()
    v,g,labels,t,kt,masks,_=split_data()
    u,f,y=v["user_id"].to_numpy(),v["feed_id"].to_numpy(),labels["target"].to_numpy()
    ref=json.loads((STALE/"stochastic.json").read_text())
    for split,tab in (("val",v),("test",t)):
        x,n,native,fields,rows=matrix(split,tab,teacher_members(split))
        if fields!=names:raise ValueError("Wrong deployment columns")
        preds={k:native+m.predict(x,num_threads=2).astype("f4") for k,m in models.items()}
        full=native+original.predict(x,num_threads=2).astype("f4")
        del x
        for mode in (("oof","temporal") if split=="val" else ("test",)):
            inc=np.load(STALE/f"stochastic-skip-{mode}.npy")
            vals={**preds,"incumbent":inc,"fixed":inc+.125*(zscore(preds["ratio"],n)-zscore(full,n))}
            if split=="test":
                rec["submission"]=blend.serialize_submission(DEST/"submission.parquet",vals["fixed"],kt,blend.TEMPLATE)
                break
            mask=masks["all" if mode=="oof" else "late"]
            per={k:score(n,y,b)[mask] for k,b in vals.items()}
            met={}
            for k,b in vals.items():
                org,sig=scores.official_report(labels,b,v,g,{"held":mask})
                np.testing.assert_allclose(org["held"],per[k].mean(),atol=2e-10,rtol=0.)
                met[k]=org["held"]
            np.testing.assert_allclose(met["incumbent"],ref["metrics"][mode]["skip"]["wave"],atol=2e-10,rtol=0.)
            for a,b in (("ratio","old"),("ratio","uniform"),("fixed","incumbent")):
                met[a+"_minus_"+b]=blend.pair(per[a],per[b],u[mask],f[mask])
            rec[mode]=met
            rec["organizer"]=sig
    (DEST/"results.json").write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n")
    print(diag,rec["oof"]["fixed"],rec["temporal"]["fixed"],flush=True)


if __name__=="__main__":main()

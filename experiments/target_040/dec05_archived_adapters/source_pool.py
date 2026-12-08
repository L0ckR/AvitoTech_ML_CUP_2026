"""Fit listwise and NDCG pairwise pools of old and newly trained source-only rankers."""
import json

import numpy as np
from scipy.special import ndtri

from ..dec04_readout.ridge import digest, score, zscore
from ..dec04_stack import scores
from ..dec05_gradient.select import buyer_fold
from ..dec05_history_choice.evaluate import NATIVE, teacher_members
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_pair_pool.fit import pairs, solve
from ..dec05_source_meta.fit import weights
from ..fdx_pilot import blend
from ..fdx_pilot.adapt import temporal_split
from ..fdx_pilot.train import write_array
from .replay import OUT as ARCHIVE

OUT = ARCHIVE/"source-pool"
FAMILIES = ("full_student","full_teachers","old20","graphs","external_proxy","bounded_fd","e125","sequence")
PRIOR = np.repeat(np.array([.53,.13,.08,.03,.10,.06,.05,.02])/2,2)
ARMS = ("listwise","pairwise")


def matrix(split):
    table,g,keys,r = scores.data(split)
    n = table["M"].to_numpy()
    def avg(arrays):
        return sum(zscore(a,n) for a in arrays)/len(arrays)
    teachers = teacher_members(split)
    family = (r["fdx"],avg([r["teacher1"],r["teacher2"]]),
              avg([r[k] for k in ("small","small1","small2")]),avg([r[k] for k in scores.OTHER]),
              np.load(scores.OUT/f"proxy-{split}.npy"),
              avg([np.load(NATIVE/f"distilled/exam-student/source-{split}.npy"),teachers[1],teachers[2]]),
              avg([teachers[3],teachers[4]]),
              avg([np.load(NATIVE.parent/f"dec05_native_trajectory/trajectory-{split}.npy"),
                   np.load(NATIVE.parent/f"dec04_neural/sequence-ranker/source-{split}.npy")]))
    x=np.empty((len(g),2*len(family)),"f4")
    for j,a in enumerate(family):
        x[:,2*j]=zscore(a,n)
        x[:,2*j+1]=ndtri(((blend.midrank(a,g)-.5)/n[g]).clip(1e-5,1-1e-5))
    if not np.isfinite(x).all(): raise ValueError(f"{split} has missing predictions")
    return x,keys


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    v,g,labels,t,kt,mask,early=split_data()
    u,f,n=[v[k].to_numpy() for k in ("user_id","feed_id","M")]
    test_users=t["user_id"].to_numpy()
    allow=~np.isin(u,test_users[test_users>0])
    key=np.where(u>0,u,-1-f.astype("i8"))
    fold=buyer_fold(u,f,5)
    _,ids,_=temporal_split()
    forward=np.isin(np.arange(len(n)),ids)
    y=labels["target"].to_numpy()
    z,kv=matrix("val")
    np.testing.assert_array_equal(kv[:,0],f[g])
    np.testing.assert_array_equal(kv[:,1],np.load(blend.FLAT/"val/cand_item_id.npy",mmap_mode="r"))
    base=z@PRIOR.astype("f4")
    px,pg,pw,check=pairs(z,base,y,n)
    fit_log=[]
    oof={k:np.empty(len(y),"f4") for k in ARMS}
    deploy={k:[] for k in ARMS}
    print("Constructed matched pairs",check,flush=True)
    for k in range(-1,5):
        fit=forward if k==-1 else allow&(fold!=k)
        hold=~forward if k==-1 else fold==k
        if np.intersect1d(key[fit],key[hold]).size: raise ValueError("Buyer overlap")
        a = weights(z,y,n,fit,PRIOR)
        rows=fit[pg]
        b = solve(np.ascontiguousarray(px[rows],dtype="f8"),pw["delta"][rows],a.astype("f8"))
        for arm,w in zip(ARMS,(a,b),strict=True):
            pred=z@w
            if k==-1:
                write_array(OUT/f"{arm}-temporal.npy",pred)
            else:
                oof[arm][hold[g]]=pred[hold[g]]
                deploy[arm].append(w)
        fit_log.append({"fold":k,"feeds":int(fit.sum()),"listwise":a.tolist(),"pairwise":b.tolist()})
        print("Fit",k,int(fit.sum()),flush=True)
    del px,pg,pw,z
    xt,ktt=matrix("test")
    np.testing.assert_array_equal(ktt,kt)
    for arm in ARMS:
        write_array(OUT/f"{arm}-oof.npy",oof[arm])
        write_array(OUT/f"{arm}-test.npy",xt@np.mean(deploy[arm],axis=0,dtype="f8").astype("f4"))
    del xt
    result={"scope":"New fit on earlier validation buyers or four of five buyer folds; source predictions include old full-train models and an external target proxy.",
            "families":FAMILIES,"family_columns":["z","normal_rank"],"prior":PRIOR.tolist(),"pairs":check,"fits":fit_log}
    def parent(mode,size): return zscore(np.load(ARCHIVE/f"{mode}.npy"),size)
    def child(arm,mode,size): return zscore(np.load(OUT/f"{arm}-{mode}.npy"),size)
    anchor=parent("temporal",n)[early[g]]
    curve={}
    for arm in ARMS:
        child_early=child(arm,"temporal",n)[early[g]]
        for w in (0.,.125,.25,.5,1.):
            curve[arm,w]=float(score(n[early],y[early[g]],(1-w)*anchor+w*child_early).mean())
    selected,frac=max(curve,key=curve.get)
    result["selection"]={"arm":selected,"share":frac,"early_feeds":int(early.sum()),"scores":{f"{arm}-{w}":s for (arm,w),s in curve.items()}}
    for mode in ("oof","temporal","test"):
        size=t["M"].to_numpy() if mode=="test" else n
        anchor=parent(mode,size)
        rows={a:child(a,mode,size) for a in ARMS}
        final=(1-frac)*anchor+frac*rows[selected]
        if mode=="test":
            # The selection may legitimately preserve the incumbent exactly.
            if frac==0:
                result["submission"]={"file":str(ARCHIVE/"submission.parquet"),"rows":len(kt),"sha256":digest(ARCHIVE/"submission.parquet")}
            else:
                result["submission"]=blend.serialize_submission(OUT/"submission.parquet",final,kt,blend.TEMPLATE)
            break
        m=mask["all" if mode=="oof" else "late"]
        rows.update(anchor=anchor,selected=final,quarter=.75*anchor+.25*rows["pairwise"])
        per={k:score(size,y,vv)[m] for k,vv in rows.items()}
        vals={}
        for k,vv in rows.items():
            obs,sig=scores.official_report(labels,vv,v,g,{"held":m})
            np.testing.assert_allclose(obs["held"],per[k].mean(),rtol=0,atol=2e-10)
            vals[k]=obs["held"]
        for a,b in (("pairwise","listwise"),("quarter","anchor"),("selected","anchor")):
            vals[f"{a}_minus_{b}"]=blend.pair(per[a],per[b],u[m],f[m])
        result[mode]=vals
        result["organizer"]=sig
    (OUT/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result["oof"],result["temporal"],flush=True)


if __name__=="__main__":
    main()

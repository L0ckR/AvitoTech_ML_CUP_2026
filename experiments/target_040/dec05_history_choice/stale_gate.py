"""Cross-fit a category-level correction for older history views using features available before a click."""
import argparse
import json

import numpy as np
from avito_ranker.data.flatten import read_flat

from ..dec04_readout import ridge
from ..dec04_stack import scores
from ..dec05_gradient.select import buyer_fold
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_expand.checkpoint import DEST as CHECKPOINT,STUDENT
from ..dec05_native_quant_profile.features import OUT as PROFILE
from ..dec05_student_views.evaluate import ANCHOR
from ..dec05_student_stale_category.evaluate import CATS,logmass,nearest
from ..dec05_student_stale_category.infer import OUT as VIEWS
from ..fdx_pilot import blend
from ..fdx_pilot.adapt import temporal_split

OUT=VIEWS/"conditional"
ARMS=("prior","trim","skip")


def features(split,tab):
    n,g,cc,cell,depth=nearest(split,tab)
    hs,h=tab["hist_off"].to_numpy(),tab["H"].to_numpy()
    hc=read_flat(split,"hist_category_id")
    counts=np.zeros((len(n),CATS),"i4")
    for j in range(len(n)):
        counts[j]=np.bincount(hc[hs[j]:hs[j]+h[j]],minlength=CATS)
    hist=np.log1p(counts[g,cc]).clip(max=4)/2
    raw=logmass(np.load(VIEWS/f"raw-{split}.npy"),n,g,cell)
    mass=np.tanh((raw+2.)/2.)
    masks=((depth>=8)&(depth<32),(depth>=32)&(depth<256))
    prior=[]
    for keep in masks:
        prior.extend([keep,keep*mass,keep*hist])
    result={"prior":np.column_stack(prior).astype("f4")}
    for arm in ("trim","skip"):
        cols=list(prior)
        for k,keep in zip((8,32),masks,strict=True):
            view=logmass(np.load(VIEWS/f"{arm}{k}-{split}.npy"),n,g,cell)
            change=(view-raw).clip(-3,3)*keep
            cols.extend((change,change*mass,change*hist))
        result[arm]=np.column_stack(cols).astype("f4")
    return n,g,result


def main(val_only):
    OUT.mkdir(exist_ok=True,parents=True)
    v,g,labels,t,kt,masks,_=split_data()
    n,vg,x=features("val",v)
    np.testing.assert_array_equal(vg,g)
    y,u,f=labels["target"].to_numpy(),v["user_id"].to_numpy(),v["feed_id"].to_numpy()
    tu=t["user_id"].to_numpy()
    ok=~np.isin(u,tu[tu>0])
    fold=buyer_fold(u,f,5)
    _,forward,_=temporal_split()
    early=np.zeros(len(v),bool);early[forward]=True
    if len(forward)!=7492 or np.any(early & ~ok):raise ValueError("Source buyer crosses evaluation")
    raw=np.load(STUDENT/"source-val.npy")
    rep={"arms":list(ARMS),"features":"two historical depth bands; native log category mass, history category count, and their interactions with each view's change in log mass",
         "regularization":1.,"maximum_fisher_norm":.12,"transfer":.125,"weights":{}}
    allval={}
    for arm in ARMS:
        a=x[arm]
        def fit(mask):
            return ridge.fit(ridge.fisher(a,raw,y,n,mask),a.shape[1],1.,trust=.12)
        w=fit(early)
        oof=np.empty_like(raw)
        for k in range(5):
            fit_mask=ok & (fold!=k)
            if np.isin(u[fit_mask & (u>0)],u[fold==k]).any():raise ValueError("Buyer overlap")
            rows=fold[g]==k
            oof[rows]=raw[rows]+a[rows]@fit(fit_mask)
        rep["weights"][arm]={"forward":w.tolist(),"test":fit(ok).tolist()}
        allval[arm]={"oof":oof,"temporal":raw+a@w}
    if not val_only: nt,_,xt=features("test",t)
    for mode in (("oof","temporal") if val_only else ("oof","temporal","test")):
        split="test" if mode=="test" else "val"
        ns=nt if mode=="test" else n
        base=np.load(STUDENT/f"source-{split}.npy")
        tree=ridge.zscore(np.load(PROFILE/f"baseline-{split}.npy"),ns)-ridge.zscore(np.load(PROFILE/f"native-{split}.npy"),ns)
        original=ridge.zscore(ridge.zscore(base,ns),ns)
        inc=.875*ridge.zscore(np.load(ANCHOR/f"{mode}.npy"),ns)+.125*original+.125*tree
        pred={arm:allval[arm][mode] if mode!="test" else base+xt[arm]@np.asarray(rep["weights"][arm]["test"],"f4") for arm in ARMS}
        fixed=inc+.125*(ridge.zscore(pred["skip"],ns)-ridge.zscore(base,ns))
        if mode=="test":
            rep["submission"]=blend.serialize_submission(OUT/"submission.parquet",fixed,kt,blend.TEMPLATE)
            break
        mask=masks["all" if mode=="oof" else "late"]
        values={**pred,"base":base,"anchor":inc,"fixed":fixed}
        per={k:ridge.score(ns,y,p)[mask] for k,p in values.items()}
        met={}
        for k,p in values.items():
            obs,sig=scores.official_report(labels,p,v,g,{"held":mask})
            np.testing.assert_allclose(obs["held"],per[k].mean(),rtol=0,atol=2e-10)
            met[k]=obs["held"]
        prior=json.loads((CHECKPOINT/"results.json").read_text())
        np.testing.assert_allclose(met["anchor"],prior[mode]["source"],rtol=0,atol=2e-10)
        for a,b in (("skip","trim"),("skip","prior"),("fixed","anchor")):
            met[a+"_minus_"+b]=blend.pair(per[a],per[b],u[mask],f[mask])
        rep[mode],rep["organizer"]=met,sig
    out=OUT/("validation.json" if val_only else "results.json")
    out.write_text(json.dumps(rep,indent=2,allow_nan=False)+"\n")
    print(rep["oof"],rep["temporal"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-only",action="store_true")
    main(parser.parse_args().val_only)

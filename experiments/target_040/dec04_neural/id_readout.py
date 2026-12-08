"""Isolate learned item identities in a single frozen sequence encoder on the bounded student."""
import json

import numpy as np
from avito_ranker.data.flatten import read_flat

from ..dec04_readout.ridge import score,zscore
from ..dec04_signal.fit import center,fit
from ..dec04_stack import scores
from ..dec05_gradient.select import buyer_fold
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_views.evaluate import ANCHOR,SOURCE
from ..fdx_pilot import blend
from ..fdx_pilot.adapt import temporal_split
from .sequence import LOW_NAMES

ENCODER=ANCHOR.parent.parent/"dec04_neural/sequence-id8"
OUT=ENCODER/"bounded-student"
ARMS=("content","identity","permuted")


def build(split,n):
    a=np.load(ENCODER/f"{split}-low.npy",mmap_mode="r")
    if list(LOW_NAMES)!=json.loads((ENCODER/"exports.json").read_text())["low"] or a.shape!=(int(n.sum()),12):
        raise ValueError("Unexpected sequence columns")
    counts=np.bincount((a[:,5]>-1.9).astype("i4"),minlength=2)
    seen=a[:,5]>-1.9
    common=center(np.column_stack([a[:,2],a[:,9],a[:,10],a[:,8],seen]),n)
    extra=np.column_stack([a[:,0]-a[:,2],a[:,3]-a[:,9],a[:,4]-a[:,10],
                           np.where(seen,a[:,5],0),np.where(a[:,11]>-1.9,a[:,11],0)])
    g=np.repeat(np.arange(len(n),dtype="i8"),n)
    category=read_flat(split,"cand_category_id").astype("i8")
    key=(g*1024+category)*2+seen
    if category.min()<0 or category.max()>=1024:raise ValueError("Category out of bounds")
    src=np.lexsort((np.random.default_rng(50183).random(len(key)),key))
    dest=np.argsort(key,kind="stable")
    np.testing.assert_array_equal(key[src],key[dest])
    control=np.empty_like(extra)
    control[dest]=extra[src]
    return {"content":common,"identity":np.column_stack([common,center(extra,n)]),
            "permuted":np.column_stack([common,center(control,n)])}, {"total":len(a),"with_id_match":int(counts[1]),
            "shuffled_rows_changed":int(np.any(extra!=control,axis=1).sum())}


def main():
    v,g,labels,t,kt,masks,_=split_data()
    u,f,n=(v[k].to_numpy() for k in ("user_id","feed_id","M"))
    tn=t["M"].to_numpy()
    tu=t["user_id"].to_numpy()
    y=labels["target"].to_numpy()
    val,receipt=build("val",n)
    test,treceipt=build("test",tn)
    OUT.mkdir(exist_ok=True,parents=True)
    result={"encoder":json.loads((ENCODER/"pretrain.json").read_text()),"validation_features":receipt,
            "test_features":treceipt,"coefficient":.125}
    base=zscore(np.load(SOURCE/"early-val.npy"),n)
    fold=buyer_fold(u,f,5)
    buyer=np.where(u>0,u,-1-f.astype("i8"))
    allowed=~np.isin(u,tu[tu>0])
    _,ids,_=temporal_split()
    forward=np.isin(np.arange(len(n)),ids)
    models={k:[] for k in ARMS}
    out={k:np.empty(len(y),"f4") for k in ARMS}
    temp={}
    for k in range(-1,5):
        keep=forward if k==-1 else allowed&(fold!=k)
        held=~forward if k==-1 else fold==k
        if np.intersect1d(buyer[keep],buyer[held]).size:raise ValueError("Buyer overlap")
        for a,x in val.items():
            w=fit(x,base,y,n,keep).astype("f4")
            if k==-1:temp[a]=x@w
            else:
                out[a][held[g]]=x[held[g]]@w
                models[a].append(w)
        print("Fit",k,int(keep.sum()),flush=True)
    for mode,corr in (("oof",out),("temporal",temp),("test",{a:test[a]@np.mean(models[a],axis=0) for a in ARMS})):
        split="test" if mode=="test" else "val"
        size=tn if split=="test" else n
        parent=zscore(np.load(SOURCE/f"early-{split}.npy"),size)
        anchor=.875*zscore(np.load(ANCHOR/f"{mode}.npy"),size)+.125*zscore(parent,size)
        solo={a:parent+corr[a] for a in ARMS}
        final=anchor+.125*(zscore(solo["identity"],size)-zscore(solo["content"],size))
        if mode=="test":
            result["submission"]=blend.serialize_submission(OUT/"submission.parquet",final,kt,blend.TEMPLATE)
            break
        sel=masks["all" if mode=="oof" else "late"]
        rows={**solo,"frozen":parent,"anchor":anchor,"fixed":final}
        by={a:score(n,y,x) for a,x in rows.items()}
        vals={}
        for a,x in rows.items():
            obs,sig=scores.official_report(labels,x,v,g,{"held":sel})
            np.testing.assert_allclose(obs["held"],by[a][sel].mean(),rtol=0,atol=2e-10)
            vals[a]=obs["held"]
        for a,b in (("identity","content"),("identity","permuted"),("fixed","anchor")):
            vals[a+"_minus_"+b]=blend.pair(by[a][sel],by[b][sel],u[sel],f[sel])
        long=sel&(v["H"].to_numpy()>=128)
        vals["history_at_least_128"]={"feeds":int(long.sum()),"fixed":float(by["fixed"][long].mean()),
                                      "anchor":float(by["anchor"][long].mean())}
        result[mode],result["organizer"]=vals,sig
    (OUT/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result["oof"],result["temporal"],flush=True)


if __name__=="__main__":
    main()

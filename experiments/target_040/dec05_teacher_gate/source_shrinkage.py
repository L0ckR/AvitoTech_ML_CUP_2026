"""Estimate how much each boosting stage transfers using later, disjoint source buyers."""
import json

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize

from ..dec04_readout.ridge import digest, score, zscore
from ..dec04_stack import scores
from ..dec05_history_choice.evaluate import teacher_members
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_views.evaluate import ANCHOR,SOURCE
from ..fdx_pilot import blend
from .fit import source
from .offset_pool import exposure
from .trees import OUT,matrix

DEST=OUT/"source-shrinkage"
STAGES=((0,16),(16,32),(48,48))


def design(model,x,base):
    pieces=[base]
    for begin,number in STAGES:
        pieces.append(model.predict(x,start_iteration=begin,num_iteration=number,num_threads=2))
    arr=np.column_stack(pieces)
    np.testing.assert_allclose(arr[:512,1:].sum(1),model.predict(x[:512],num_threads=1),rtol=0,atol=1e-10)
    return arr


def estimate(features,n,y,exposure_offset,probability,mode):
    off=n.cumsum()-n
    g=np.repeat(np.arange(len(n)),n)
    click=np.add.reduceat(y,off)
    classes=np.digitize(probability,[.25,.80])
    freq=np.bincount(classes[click>0],minlength=3)
    weight=(click>0)/(3*freq[classes])
    mass=weight[g]*y/np.maximum(click[g],1)
    if mode=="temperature":
        features=np.column_stack((features[:,0],features[:,1:].sum(1)))
    prior=np.ones(features.shape[1])
    target=mass@features
    def objective(coef):
        v=features@coef+exposure_offset
        top=np.maximum.reduceat(v,off)
        exp=np.exp(v-top[g])
        denom=np.add.reduceat(exp,off)
        nll=np.dot(weight,top+np.log(denom))-np.dot(mass,v)
        grad=(exp*(weight/denom)[g])@features-target
        return nll+.0025*np.sum((coef-prior)**2),grad+.005*(coef-prior)
    sol=minimize(objective,prior,jac=True,method="L-BFGS-B",bounds=[(.05,3.)]+[(0.,3.)]*(len(prior)-1),
                 options={"maxiter":75,"gtol":1e-7,"ftol":1e-12})
    if not sol.success:raise ValueError(sol.message)
    return (np.r_[sol.x[0],np.repeat(sol.x[1],3)] if mode=="temperature" else sol.x)


def main():
    DEST.mkdir(exist_ok=True,parents=True)
    table,raw,y,role,prob,src=source()
    x,n,base,names,_=matrix("train",table,raw)
    model=lgb.Booster(model_file=str(OUT/"residual.lgb"))
    if names!=model.feature_name():raise ValueError("Wrong feature order")
    off=n.cumsum()-n
    g=np.repeat(np.arange(len(n)),n)
    offset=exposure(table,role,prob,n,off,g)
    ts,u=(table[k].to_numpy() for k in ("timestamp","user_id"))
    border=np.median(ts[role==1])
    witness=(role==1)&(ts>=border)
    fit=(role==1)&(ts<border)&~np.isin(u,u[witness & (u>0)])
    if not np.any(witness) or np.any(np.isin(u[fit & (u>0)],u[witness])):
        raise ValueError("Invalid source fitting split")
    h=(role==1)[g]
    parts=design(model,x[h],base[h])
    del x,raw
    train_rows=fit[g][h]
    weights={"fixed":np.ones(4)}
    for arm in ("temperature","stages"):
        weights[arm]=estimate(parts[train_rows],n[fit],y[fit[g]],offset[fit[g]],prob[fit],arm)
    ix=witness[g][h]
    source_check={k:float(score(n[witness],y[witness[g]],parts[ix]@v).mean()) for k,v in weights.items()}
    rep={"base_tree":digest(OUT/"residual.lgb"),"source":src["split"],"fit_feeds":int(fit.sum()),"later_feeds":int(witness.sum()),
         "coefficients":{k:x.tolist() for k,x in weights.items()},"source_check":source_check,"transfer_share":.125}
    v,g,labels,t,kt,masks,_=split_data()
    u,f,y=v["user_id"].to_numpy(),v["feed_id"].to_numpy(),labels["target"].to_numpy()
    prior=json.loads((OUT/"verified/receipt.json").read_text())
    for split,tab in (("val",v),("test",t)):
        x,n,native,names,_=matrix(split,tab,teacher_members(split))
        parts=design(model,x,native)
        core=zscore(native,n)
        pred={k:parts@c for k,c in weights.items()}
        # Keep the original raw FP32 sum exactly for comparison with the shipped ensemble.
        pred["fixed"]=native+model.predict(x,num_threads=2).astype("f4")
        del x
        stud=zscore(zscore(np.load(SOURCE/f"early-{split}.npy"),n),n)
        for mode in (("oof","temporal") if split=="val" else ("test",)):
            shared=.875*zscore(np.load(ANCHOR/f"{mode}.npy"),n)+.125*stud
            mixed={k:shared+.125*(zscore(s,n)-core) for k,s in pred.items()}
            if mode=="test":
                rep["submission"]=blend.serialize_submission(DEST/"submission.parquet",mixed["stages"],kt,blend.TEMPLATE)
                break
            mask=masks["all" if mode=="oof" else "late"]
            all_scores={**mixed,**{k+"_tree":s for k,s in pred.items()}}
            per={k:score(n,y,s)[mask] for k,s in all_scores.items()}
            met={}
            for k,s in all_scores.items():
                obs,sig=scores.official_report(labels,s,v,g,{"held":mask})
                np.testing.assert_allclose(obs["held"],per[k].mean(),rtol=0,atol=2e-10)
                met[k]=obs["held"]
            np.testing.assert_allclose(met["fixed"],prior[mode]["ndcg"],rtol=0,atol=2e-10)
            for a,b in (("stages","fixed"),("stages","temperature"),("stages_tree","fixed_tree")):
                met[a+"_minus_"+b]=blend.pair(per[a],per[b],u[mask],f[mask])
            rep[mode],rep["organizer"]=met,sig
    (DEST/"results.json").write_text(json.dumps(rep,indent=2,allow_nan=False)+"\n")
    print(rep["coefficients"],rep["source_check"],rep["oof"],rep["temporal"],flush=True)


if __name__=="__main__":
    main()

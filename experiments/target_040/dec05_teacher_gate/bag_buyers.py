"""Pair four feature seeds with four leave-a-buyer-fold-out native residual trees."""
import gc
import json

import lightgbm as lgb
import numpy as np

from ..dec04_readout.ridge import digest,score,zscore
from ..dec04_stack import scores
from ..dec05_global_panel.train import CONFIG,ROUNDS
from ..dec05_gradient.select import buyer_fold
from ..dec05_history_choice.evaluate import teacher_members
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_stale_category.infer import OUT as STALE
from ..fdx_pilot import blend
from .fit import source
from .offset_pool import exposure
from .trees import matrix,OUT

DEST=OUT/"bagged-buyers"
SEEDS=(CONFIG["seed"],7919,13147,21523)


def main():
    DEST.mkdir(exist_ok=True,parents=True)
    tab,raw,y,role,prob,canonical=source()
    u,f=tab["user_id"].to_numpy(),tab["feed_id"].to_numpy()
    fol=buyer_fold(u,f,len(SEEDS))
    x,n,native,names,_=matrix("train",tab,raw)
    g=np.repeat(np.arange(len(n)),n)
    pos=exposure(tab,role,prob,n,n.cumsum()-n,g)
    held=role==1
    holdrows=held[g]
    original=lgb.Booster(model_file=str(OUT/"residual.lgb"))
    models={"all":[],"drop":[]}
    rec={"source_split":canonical["split"],"seeds":SEEDS,"rounds":ROUNDS,"fixed_share":.125,"counts":{},"held_source":{}}
    if np.isin(u[(role==0)&(u>0)],u[held]).any():raise ValueError("Crossing source buyer")
    for j,seed in enumerate(SEEDS):
        for arm in models:
            use=(role==0)&((fol!=j) if arm=="drop" else True)
            path=DEST/f"{arm}-{j}.lgb"
            if arm=="all" and j==0:
                model=original
            elif path.exists():
                model=lgb.Booster(model_file=str(path))
            else:
                rows=use[g]
                ds=lgb.Dataset(x[rows],label=y[rows],group=n[use],init_score=(pos+native)[rows],feature_name=names)
                model=lgb.train({**CONFIG,"seed":seed},ds,num_boost_round=ROUNDS)
                tmp=path.with_suffix(".pending")
                model.save_model(tmp)
                tmp.replace(path)
                del ds
            if model.current_iteration()!=ROUNDS or model.feature_name()!=names:raise ValueError("Incomplete tree")
            models[arm].append(model)
            rec["counts"][arm+str(j)]={"feeds":int(use.sum()),"candidates":int(n[use].sum()),
                "model_sha":digest(OUT/"residual.lgb" if arm=="all" and j==0 else path)}
            print(arm,j,rec["counts"][arm+str(j)]["feeds"],flush=True)

    def predictions(x,native):
        return {k:native+np.mean([m.predict(x,num_threads=2).astype("f4") for m in arm],axis=0)
                for k,arm in models.items()}
    xv=x[holdrows]
    held_pred=predictions(xv,native[holdrows])
    for arm,a in held_pred.items():
        per=score(n[held],y[holdrows],a)
        rec["held_source"][arm]={key:float(per[mask].mean()) for key,mask in (
            ("all",np.ones(len(per),bool)),("high",prob[held]>=.8),("mixed",(prob[held]>=.25)&(prob[held]<.8)))}
    del x,xv,g,raw
    gc.collect()
    v,g,labels,t,kt,masks,_=split_data()
    u,f,y=v["user_id"].to_numpy(),v["feed_id"].to_numpy(),labels["target"].to_numpy()
    ref=json.loads((STALE/"stochastic.json").read_text())
    for split,tab in (("val",v),("test",t)):
        x,n,native,fields,rows=matrix(split,tab,teacher_members(split))
        if fields!=names:raise ValueError("Different scoring input columns")
        np.testing.assert_array_equal(rows,np.arange(len(rows)))
        p=predictions(x,native)
        p["single"]=native+original.predict(x,num_threads=2).astype("f4")
        del x
        for mode in (("oof","temporal") if split=="val" else ("test",)):
            inc=np.load(STALE/f"stochastic-skip-{mode}.npy")
            vals={**p,"incumbent":inc}
            for arm in models:vals[arm+"_fixed"]=inc+.125*(zscore(p[arm],n)-zscore(p["single"],n))
            if mode=="test":
                rec["submission"]=blend.serialize_submission(DEST/"submission.parquet",vals["drop_fixed"],kt,blend.TEMPLATE)
                break
            mask=masks["all" if mode=="oof" else "late"]
            per={k:score(n,y,b)[mask] for k,b in vals.items()}
            met={}
            for k,b in vals.items():
                official,sig=scores.official_report(labels,b,v,g,{"held":mask})
                np.testing.assert_allclose(official["held"],per[k].mean(),atol=2e-10,rtol=0.)
                met[k]=official["held"]
            np.testing.assert_allclose(met["incumbent"],ref["metrics"][mode]["skip"]["wave"],atol=2e-10,rtol=0.)
            for a,b in (("drop","all"),("all","single"),("drop_fixed","all_fixed"),("drop_fixed","incumbent")):
                met[a+"_minus_"+b]=blend.pair(per[a],per[b],u[mask],f[mask])
            rec[mode]=met
            rec["organizer"]=sig
    (DEST/"results.json").write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n")
    print(rec["held_source"],rec["oof"]["drop_fixed"],rec["temporal"]["drop_fixed"],flush=True)


if __name__=="__main__":main()

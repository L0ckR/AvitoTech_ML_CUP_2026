"""Reapply the bounded source-tree correction to the frozen historical ensemble."""
import json

import lightgbm as lgb
import numpy as np

from ..dec04_readout.ridge import digest, score, zscore
from ..dec04_stack import scores
from ..dec05_history_choice.evaluate import teacher_members
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_teacher_gate.trees import OUT as TREES,matrix
from ..fdx_pilot import blend
from .replay import OUT as ARCHIVE


def main():
    v,g,labels,t,kt,masks,early=split_data()
    u,f,y=v["user_id"].to_numpy(),v["feed_id"].to_numpy(),labels["target"].to_numpy()
    old=json.loads((ARCHIVE/"results.json").read_text())
    model=lgb.Booster(model_file=str(TREES/"residual.lgb"))
    dest=ARCHIVE/"bounded-tree"
    dest.mkdir(exist_ok=True)
    result={"scope":"Historical full-train anchor and a tree fitted only on bounded, held-native source feeds.",
            "model_sha":digest(TREES/"residual.lgb"),"fixed":.125}
    for split,tab in (("val",v),("test",t)):
        x,n,native,names,_=matrix(split,tab,teacher_members(split))
        if model.feature_name()!=names:raise ValueError("Wrong residual features")
        delta=zscore(native+model.predict(x,num_threads=2).astype("f4"),n)-zscore(native,n)
        if split=="val":
            initial=zscore(np.load(ARCHIVE/"temporal.npy"),n)
            alpha_grid=(0.,.0625,.125,.25)
            curve={a:float(score(n[early],y[early[g]],(initial+a*delta)[early[g]]).mean()) for a in alpha_grid}
            alpha=max(curve,key=curve.get)
            result["early"]={"selected":alpha,"curve":curve,"buyers_held_feeds":int(early.sum())}
        for mode in (("oof","temporal") if split=="val" else ("test",)):
            base=zscore(np.load(ARCHIVE/f"{mode}.npy"),n)
            pred=base+alpha*delta
            if split=="test":
                if alpha==0:
                    result["submission"]={"file":str(ARCHIVE/"submission.parquet"),"sha256":digest(ARCHIVE/"submission.parquet"),"rows":len(kt)}
                else:result["submission"]=blend.serialize_submission(dest/"submission.parquet",pred,kt,blend.TEMPLATE)
                break
            mask=masks["all" if mode=="oof" else "late"]
            values={"anchor":base,"selected":pred,"fixed":base+.125*delta}
            pv={a:score(n,y,b)[mask] for a,b in values.items()}
            met={}
            for a,b in values.items():
                obs,sig=scores.official_report(labels,b,v,g,{"held":mask})
                np.testing.assert_allclose(obs["held"],pv[a].mean(),rtol=0,atol=2e-10)
                met[a]=obs["held"]
            np.testing.assert_allclose(met["anchor"],old["metrics"][mode][old["selection"]]["ndcg"],atol=2e-10,rtol=0)
            for a in ("selected","fixed"):met[a+"_minus_anchor"]=blend.pair(pv[a],pv["anchor"],u[mask],f[mask])
            result[mode],result["organizer"]=met,sig
    (dest/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result["early"],result["oof"],result["temporal"],flush=True)


if __name__=="__main__":
    main()

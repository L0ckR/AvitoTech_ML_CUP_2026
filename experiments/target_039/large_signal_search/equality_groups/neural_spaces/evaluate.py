"""Test a production-trained nonlinear residual on the existing two-seed expert."""
import json
from pathlib import Path

import numpy as np
import polars as pl
from ...choice_expert.evaluate import (prepare,components,centered,calibration,ranked_metrics,
    FIT_END,TUNE_END,KEYS,official_scorer,transfer,BINS)
from ...choice_expert.release.second import HERE as RELEASE, WORK as CHOICE
from experiments.neural_fulltrain_20261117.compare import digest

HERE=Path(__file__).resolve().parent
WORK=Path("/tmp/avito-neural-spaces")


def main():
    raw,fit,current,anchor=prepare()
    y,f,i,t=(raw[k].to_numpy() for k in ("target","feed_id","item_id","timestamp"))
    st,sz=components(f)
    def load(path):
        x=pl.read_parquet(path)
        assert x.select(KEYS).cast(raw.select(KEYS).schema).equals(raw.select(KEYS))
        return x
    projected=load(WORK/"validation.parquet")
    half=load(CHOICE/"validation-predictions-equal-42-666.parquet")
    base=load(CHOICE/"validation-predictions.parquet")
    coef=json.loads((RELEASE/"equal-42-666.json").read_text())
    assert digest(CHOICE/"validation-predictions-equal-42-666.parquet")==coef["input_sha256"]
    weights=coef["weights"]["personal_vs_intrinsic"]
    x=half["direct"].to_numpy().astype(float)-half["intrinsic"].to_numpy().astype(float)
    improved=(weights["base"]*anchor+weights["expert"]*centered(x,st,sz)/weights["scale"]).astype("f4")
    scores={"current":current,"current_plus_choice":improved,"source_expert42":base["direct"].to_numpy()}
    coeff={}
    for arm in ("f2","random"):
        sig=projected[arm].to_numpy().astype(float)
        scores[f"source_plus_{arm}"]=(scores["source_expert42"]+sig).astype("f4")
        # Replace the single expert trained above inside the 1/2 ensemble, retaining the original 7,533-feed calibration.
        replaced=x+.5*sig
        scores[f"replace42_{arm}"]=(weights["base"]*anchor+
               weights["expert"]*centered(replaced,st,sz)/weights["scale"]).astype("f4")
        for name,a in (("current",anchor),("current_plus_choice",improved.astype(float))):
            k=f"{name}_plus_{arm}"
            scores[k],coeff[k]=calibration(a,sig,y,f,fit,st,sz)
    bins=json.loads(BINS.read_text())["bins"];scorer=official_scorer()
    out={"training":json.loads((HERE/"training.json").read_text()),"fit_feeds":len(np.unique(f[fit])),
        "input_sha256":digest(WORK/"validation.parquet"),"basis_sha256":digest(Path("/tmp/avito-f2-entity/basis.npz")),
        "weights":coeff,"waves":{}}
    for wave,sel in (("early",(t>FIT_END)&(t<=TUNE_END)),("late",t>TUNE_END),("pooled",t>FIT_END)):
        yy,ff,ii=y[sel],f[sel],i[sel]; sz=components(ff)[1]
        nd,top={},{}
        for k,v in scores.items():
            nd[k],top[k]=ranked_metrics(v[sel],ff,ii,yy)
            if wave!="pooled":
                official=scorer(pl.DataFrame({"feed_id":ff,"target":yy,"score":v[sel].astype("f4")}))
                np.testing.assert_allclose(nd[k].mean(),official["ndcg"],atol=1e-12)
        expected=coef["waves"][wave]["metrics"]["add_personal_vs_intrinsic"]["ndcg"]
        np.testing.assert_allclose(nd["current_plus_choice"].mean(),expected,atol=1e-12,rtol=0)
        def contrast(a,b):
            d=nd[a]-nd[b]
            return {"delta_ndcg":float(d.mean()),"delta_public_weights":transfer(d,sz,bins),
                    "positive_to_top1":int(((yy[top[a]]>0)&(yy[top[b]]==0)).sum()),
                    "positive_lost_top1":int(((yy[top[a]]==0)&(yy[top[b]]>0)).sum()),
                    "top1_changed":int((ii[top[a]]!=ii[top[b]]).sum()),
                    "improved_feeds":int((d>1e-12).sum()),"worse_feeds":int((d< -1e-12).sum())}
        comp={}
        for prefix,b in (("current","current"),("current_plus_choice","current_plus_choice"),("source","source_expert42")):
            for a in ("f2","random"):
                comp[f"{prefix}_{a}_minus_base"]=contrast(f"{prefix}_plus_{a}",b)
            comp[f"{prefix}_real_minus_random"]=contrast(f"{prefix}_plus_f2",f"{prefix}_plus_random")
        for arm in ("f2","random"):
            comp[f"replace42_{arm}_minus_base"]=contrast(f"replace42_{arm}","current_plus_choice")
        comp["replace42_real_minus_random"]=contrast("replace42_f2","replace42_random")
        out["waves"][wave]={"ndcg":{k:float(v.mean()) for k,v in nd.items()},"contrasts":comp}
        print(wave,comp["current_plus_choice_f2_minus_base"],comp["current_plus_choice_real_minus_random"],flush=True)
    (HERE/"results.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__": main()

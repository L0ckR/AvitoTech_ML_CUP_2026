"""Transfer two independent adaptations trained on the same bounded source roster."""
import json

import numpy as np

from ..dec04_readout.ridge import digest, score, zscore
from ..dec04_stack import scores
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_views.evaluate import ANCHOR, OUT as VIEWS, SOURCE
from ..fdx_pilot import blend

MODELS = ("e125-checkpoints","sequence-ranker")
OUT = VIEWS.parent/"dec04_neural/paired-adaptation"


def main():
    v,g,labels,t,kt,masks,_=split_data()
    u,f,y=v["user_id"].to_numpy(),v["feed_id"].to_numpy(),labels["target"].to_numpy()
    manifest=[json.loads((OUT.parent/s/"source.json").read_text()) for s in ("e125","sequence-ranker")]
    if len({s["roster_sha256"] for s in manifest})!=1 or any(s["selected"]!=630241 for s in manifest):
        raise ValueError("Source rosters differ")
    OUT.mkdir(exist_ok=True,parents=True)
    receipts=json.loads((VIEWS/"verified/receipt.json").read_text())
    result={"models":MODELS,"source_roster_sha256":manifest[0]["roster_sha256"],"inside_pair":.5,"transfer_share":.125,"inputs":{}}
    for mode in ("oof","temporal","test"):
        split="test" if mode=="test" else "val"
        n=(t if split=="test" else v)["M"].to_numpy()
        stage="oof" if mode=="test" else mode
        assets={}
        values={}
        for model in MODELS:
            for name in ("source",stage):
                p=OUT.parent/model/f"{name}-{split}.npy"
                a=np.load(p,mmap_mode="r")
                if len(a)!=len(y if split=="val" else kt) or not np.isfinite(a).all():
                    raise ValueError(f"Incomplete score {p}")
                assets[f"{model}-{name}"]=digest(p)
                values[model+"-"+name]=zscore(a,n)
        src=sum(values[m+"-source"] for m in MODELS)/2
        ft=sum(values[m+"-"+stage] for m in MODELS)/2
        base=.875*zscore(np.load(ANCHOR/f"{mode}.npy"),n)+.125*zscore(zscore(np.load(SOURCE/f"early-{split}.npy"),n),n)
        # Freeze the weight and apply only the difference caused by adaptation.
        final=base+.125*(ft-src)
        result["inputs"][mode]=assets
        if mode=="test":
            result["submission"]=blend.serialize_submission(OUT/"submission.parquet",final,kt,blend.TEMPLATE)
            break
        mask=masks["all" if mode=="oof" else "late"]
        rows={**values,"source_pair":src,"adapted_pair":ft,"anchor":base,"fixed":final}
        per={k:score(n,y,a)[mask] for k,a in rows.items()}
        vals={}
        for k,a in rows.items():
            obs,sig=scores.official_report(labels,a,v,g,{"held":mask})
            np.testing.assert_allclose(obs["held"],per[k].mean(),rtol=0,atol=2e-10)
            vals[k]=obs["held"]
        np.testing.assert_allclose(vals["anchor"],receipts[mode]["ndcg"],atol=2e-10,rtol=0)
        for a,b in (("adapted_pair","source_pair"),("fixed","anchor")):
            vals[a+"_minus_"+b]=blend.pair(per[a],per[b],u[mask],f[mask])
        result[mode],result["organizer"]=vals,sig
    (OUT/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result["oof"],result["temporal"],flush=True)


if __name__=="__main__":
    main()

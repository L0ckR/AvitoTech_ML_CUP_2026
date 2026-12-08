"""Transfer the measured 16k update to the latest bounded ensemble at the original 1/8 share."""
import json

import numpy as np

from ..dec04_readout.ridge import digest, score, zscore
from ..dec04_stack import scores
from ..dec05_history_choice.evaluate import RICH
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .fit import DEST

STUDENT = DEST/"student"
ANCHOR = DEST/"offset-pool"
OUT = STUDENT/"on-offset-pool"


def main():
    v,g,labels,t,keys,subsets,_=split_data()
    u,f,n = [v[k].to_numpy() for k in ("user_id","feed_id","M")]
    y = labels["target"].to_numpy()
    choice=json.loads((STUDENT/"results.json").read_text())["selected_on_early"]
    parent_dir=RICH/"exam-adapted"
    parent=json.loads((parent_dir/"teacher-choice.json").read_text())["checkpoint"]
    sha=digest(ANCHOR/"submission.parquet")
    if sha!="c2a4d90a5aded65997b4f0935eb71bea71c4dfc391b95aa9c47bd47a7848c87a": raise ValueError("Anchor changed")
    if digest(parent_dir/f"{parent}.pt")!=json.loads((STUDENT/"protocol.json").read_text())["initial_sha"]:
        raise ValueError("Wrong unfitted control")
    result={"scope":"Original 1/8 share and early-selected source update on the newer bounded ensemble",
            "parent":parent,"student":choice,"anchor_sha256":sha}
    OUT.mkdir(exist_ok=True,parents=True)
    for mode in ("oof","temporal","test"):
        split="test" if mode=="test" else "val"
        size=t["M"].to_numpy() if mode=="test" else n
        base=zscore(np.load(ANCHOR/f"{mode}.npy"),size)
        p=zscore(np.load(parent_dir/f"{parent}-{split}.npy"),size)
        s=zscore(np.load(STUDENT/f"{choice}-{split}.npy"),size)
        control=.875*base+.125*p
        final=.875*base+.125*s
        write_array(OUT/f"{mode}.npy",final)
        if mode=="test":
            result["submission"]=blend.serialize_submission(OUT/"submission.parquet",final,keys,blend.TEMPLATE)
            result["changes"]=blend.test_changes(final,base,np.repeat(np.arange(len(size)),size),size,keys[:,1])
            break
        mask=subsets["all" if mode=="oof" else "late"]
        rows={"anchor":base,"with_parent":control,"with_student":final}
        per={k:score(size,y,vv)[mask] for k,vv in rows.items()}
        vals={}
        for name,vv in rows.items():
            obs,sig=scores.official_report(labels,vv,v,g,{"held":mask})
            np.testing.assert_allclose(obs["held"],per[name].mean(),rtol=0,atol=2e-10)
            vals[name]=obs["held"]
        for ref in ("anchor","with_parent"):
            vals[f"versus_{ref}"]=blend.pair(per["with_student"],per[ref],u[mask],f[mask])
        result[mode]=vals
        result["organizer"]=sig
    (OUT/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result,flush=True)


if __name__=="__main__":
    main()

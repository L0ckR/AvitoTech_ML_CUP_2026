"""Rebuild the fixed 12.5% student submission directly from its three saved parent forecasts."""
import json

import numpy as np

from ..dec04_readout.ridge import digest, score, zscore
from ..dec04_stack import scores
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_pair_pool.combine_trajectory import PAIR, TAG, TRAJECTORY
from ..fdx_pilot import blend
from .evaluate import OUT, SOURCE


def main():
    v,g,labels,t,keys,masks,_=split_data()
    report=json.loads((OUT/"results.json").read_text())
    if report["selection"]!="full" or digest(SOURCE/"selected.pt")!=report["student_sha256"]:
        raise ValueError("Selected feature view or averaged checkpoint changed")
    expected="10e2effbbb37da20daee41ccbf4fe73502828a9f43ec3fd397a116693beaeec5"
    dest=OUT/"verified"
    dest.mkdir(exist_ok=True,parents=True)
    receipt={"student_sha256":report["student_sha256"],"inputs":{}}
    for mode in ("oof","temporal","test"):
        split="test" if mode=="test" else "val"
        n=t["M"].to_numpy() if mode=="test" else v["M"].to_numpy()
        paths=(PAIR/f"{mode}.npy",TRAJECTORY/f"{TAG}-{mode}.npy",SOURCE/f"early-{split}.npy")
        pair,trajectory,student=(zscore(np.load(p,mmap_mode="r"),n) for p in paths)
        base=zscore(.5*(pair+trajectory),n)
        final=.875*base+.125*zscore(student,n)
        receipt["inputs"][mode]=[{"file":str(p),"sha256":digest(p)} for p in paths]
        if mode=="test":
            output=blend.serialize_submission(dest/"submission.parquet",final,keys,blend.TEMPLATE)
            if output["sha256"]!=expected: raise ValueError(f"Different released Parquet: {output['sha256']}")
            receipt["submission"]=output
            break
        mask=masks["all" if mode=="oof" else "late"]
        obs,sig=scores.official_report(labels,final,v,g,{"held":mask})
        actual=score(n,labels["target"].to_numpy(),final)[mask].mean()
        np.testing.assert_allclose([actual,obs["held"]],report[mode]["combined"],rtol=0,atol=2e-10)
        receipt[mode]={"ndcg":obs["held"],"feeds":int(mask.sum())}
        receipt["organizer"]=sig
    (dest/"receipt.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
    print(receipt["oof"],receipt["temporal"],receipt["submission"],flush=True)


if __name__=="__main__":
    main()

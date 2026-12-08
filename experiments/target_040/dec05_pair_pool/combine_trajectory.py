"""Verify an equal blend of the two frozen bounded submissions in their original candidate order."""
import json

import numpy as np

from ..dec04_ensemble.mixer import HOST
from ..dec04_readout.ridge import digest, score, zscore
from ..dec04_stack import scores
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array

PAIR = HOST/"dec05_pair_pool/standalone"
TRAJECTORY = HOST/"dec05_native_trajectory"
TAG = "experimental-strict-gradient-trajectory-early"
OUT = HOST/"dec05_pair_pool/trajectory-equal"


def main():
    val, g, lab, test, keys, masks, _ = split_data()
    u, f, n = [val[k].to_numpy() for k in ("user_id", "feed_id", "M")]
    yt = lab["target"].to_numpy()
    a = digest(PAIR/"submission.parquet")
    b = digest(TRAJECTORY/f"{TAG}.parquet")
    release = HOST/"dec05_source_meta/first/fixed"
    if digest(release/"submission.parquet")!="b48011c54ec2e3591cd061c6cafb8510dc358753e806641d49cf827bb6978163":
        raise ValueError("Previous candidate changed")
    if (a,b) != ("165a9559bf04691ebe6b7a172e927712eec9bd7bb7e46a5e13db0c0144541026",
                 "fbe3ef18736b6c33bac745c75efe283c4025b3e6dcd78510f408d71c5670fea1"):
        raise ValueError("Parents changed")
    OUT.mkdir(exist_ok=True, parents=True)
    nt = test["M"].to_numpy()
    rec = dict(parent_sha256=dict(pair=a,trajectory=b), fraction=.5,
               scope="post-hoc comparison of existing 20% recipes; equal weights fixed before scoring this combination")
    for mode in ("oof","temporal","test"):
        size = nt if mode=="test" else n
        x = zscore(np.load(PAIR/f"{mode}.npy"),size)
        t = zscore(np.load(TRAJECTORY/f"{TAG}-{mode}.npy"),size)
        out = .5*(x+t)
        write_array(OUT/f"{mode}.npy",out)
        if mode=="test":
            rec["submission"] = blend.serialize_submission(OUT/"submission.parquet",out,keys,blend.TEMPLATE)
            rec["test_vs_previous"] = blend.test_changes(out,np.load(release/"test.npy"),
                np.repeat(np.arange(len(nt)),nt),nt,keys[:,1])
            break
        mask = masks["all"] if mode=="oof" else masks["late"]
        rows = {"equal":out,"pair":x,"trajectory":t,"previous":np.load(release/f"{mode}.npy")}
        part = {k:score(n,yt,v)[mask] for k,v in rows.items()}
        vals = {}
        for k, s in rows.items():
            obs,sig = scores.official_report(lab,s,val,g,{"held":mask})
            np.testing.assert_allclose(part[k].mean(),obs["held"],atol=2e-10,rtol=0.)
            vals[k] = obs["held"]
        for k in ("pair","trajectory","previous"):
            vals["vs_"+k] = blend.pair(part["equal"],part[k],u[mask],f[mask])
        rec[mode]=vals
    rec["scorer"] = sig
    (OUT/"results.json").write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n")
    print(rec, flush=True)


if __name__=="__main__":
    main()

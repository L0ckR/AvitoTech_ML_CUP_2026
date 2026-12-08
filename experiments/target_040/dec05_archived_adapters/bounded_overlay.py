"""Transfer the new bounded ranker into the historical ensemble and check both held views."""
import json
import shutil

import numpy as np
import polars as pl

from ..dec04_readout.ridge import digest, score, zscore
from ..dec04_stack import scores
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .replay import OUT as ARCHIVE

BOUNDED = ARCHIVE.parent / "dec05_teacher_gate/offset-pool"
OUT = ARCHIVE / "bounded-overlay"
GRID = (0., .0625, .125, .25)


def main():
    v,g,labels,t,keys,subsets,early = split_data()
    u,f,n = [v[k].to_numpy() for k in ("user_id","feed_id","M")]
    y = labels["target"].to_numpy()
    nt = t["M"].to_numpy()
    sha = [digest(p/"submission.parquet") for p in (ARCHIVE,BOUNDED)]
    if sha!=["f88ce10ca236e8984541aff43afc17db00eebaa4c97fe984f09d90fca1907d58",
             "c2a4d90a5aded65997b4f0935eb71bea71c4dfc391b95aa9c47bd47a7848c87a"]:
        raise ValueError("A parent submission changed")
    OUT.mkdir(exist_ok=True,parents=True)
    def parents(mode,size):
        return [zscore(np.load(p/f"{mode}.npy"),size) for p in (ARCHIVE,BOUNDED)]
    a,b = parents("temporal",n)
    early_rows = early[g]
    curve = {w:float(score(n[early],y[early_rows],((1-w)*a+w*b)[early_rows]).mean()) for w in GRID}
    chosen = max(curve,key=curve.get)
    result = {"source_files_sha256":sha, "early_feeds":int(early.sum()),"early_grid":curve,"selected":chosen,
              "scope":"Contains the existing full-train archive. The bounded parent used the common 630241-feed source panel."}
    for mode in ("oof","temporal","test"):
        size = nt if mode=="test" else n
        a,b = parents(mode,size)
        p = a if chosen==0 else (1-chosen)*a+chosen*b
        if mode=="test":
            # Preserve the exact published archive on a zero-weight selection.
            if chosen==0: p=np.load(ARCHIVE/"test.npy")
            write_array(OUT/"test.npy",p)
            result["submission"]=blend.serialize_submission(OUT/"submission.parquet",p,keys,blend.TEMPLATE)
            if chosen==0 and result["submission"]["sha256"]!=sha[0]:
                # Polars may choose a different Parquet layout for identical rows.
                archived, rebuilt = ARCHIVE/"submission.parquet", OUT/"submission.parquet"
                if not pl.read_parquet(archived).equals(pl.read_parquet(rebuilt)):
                    raise ValueError("Zero-weight scores or keys changed")
                pending = OUT/"submission.pending"
                shutil.copyfile(archived,pending)
                pending.replace(rebuilt)
                result["submission"]["sha256"]=digest(rebuilt)
            break
        mask=subsets["all" if mode=="oof" else "late"]
        pred={"archive":a,"bounded":b,"selected":p,"fixed_eighth":.875*a+.125*b}
        per={k:score(size,y,vv)[mask] for k,vv in pred.items()}
        vals={}
        for name,vv in pred.items():
            obs,sig=scores.official_report(labels,vv,v,g,{"held":mask})
            np.testing.assert_allclose(per[name].mean(),obs["held"],rtol=0,atol=2e-10)
            vals[name]=obs["held"]
        for name in ("selected","fixed_eighth"):
            vals[name+"_minus_archive"]=blend.pair(per[name],per["archive"],u[mask],f[mask])
        result[mode]=vals
        result["organizer"]=sig
        write_array(OUT/f"{mode}.npy",np.load(ARCHIVE/f"{mode}.npy") if chosen==0 else p)
    (OUT/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result,flush=True)


if __name__=="__main__":
    main()

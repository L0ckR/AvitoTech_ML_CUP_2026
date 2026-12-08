"""Known-before-display row and feed inputs, identical for the single and mixture rankers."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from ..dec04_exposure import fit
from ..dec04_shift.sample import summarize, FEATURES
from ..dec04_stack import scores
from ..fdx_pilot import blend

OUT = fit.OUT.parent/"dec04_count"
FAMILIES = {
    "full": [blend.CACHE/"fdx-pilot-all"/f"{k}-{{}}.npy" for k in ("fdx","baseline","teacher")],
    "old20": [blend.CACHE/"fdx-20pct"/f"{k}-{{}}.npy" for k in ("fdx","baseline","teacher")],
    "strict": [blend.CACHE/"dec04_neural/content/source-{}.npy",blend.CACHE/"dec04_neural/e125/source-{}.npy",
               fit.OUT.parent/"dec04_shift/density-{}.npy"],
}
ROW_NAMES = ("f1","f2","f3","f4","f5","cos_user","max_history","centrality","ctx_nd_hcent",
             "ctx_nd_knn_h_dev","ctx_hn_margin","ctx_hs_mutual","history_category_8","history_category_256",
             "closest_age","best_minus_second","newest_cos","closest_in_category","recent4_peak",
             "recent16_mean","type2_peak","type4_peak","type5plus_peak","candidate_missing","same_category_slate")


def norm(x, start, n, groups):
    a=x.astype("f8")
    mu=np.add.reduceat(a,start)/n
    centered=a-mu[groups]
    sd=np.sqrt(np.add.reduceat(centered*centered,start)/n)
    return (centered/np.maximum(sd[groups],1e-5)).clip(-5,5).astype("f"), mu.astype("f"),sd.astype("f")


def prepare(split):
    t,r,keys=blend.load_split(blend.FLAT,split,scores.ALIGN[split])
    start=t["cand_off"].to_numpy()
    n=t["M"].to_numpy()
    meta=summarize(t,np.arange(len(t)),split)
    x,info,_=fit.matrix(split)
    cols=[norm(x[:,info["features"].index(s)],start,n,r)[0] for s in ROW_NAMES]
    folder=OUT/split
    folder.mkdir(exist_ok=True,parents=True)
    np.save(folder/"common.npy",np.column_stack(cols))
    for family,paths in FAMILIES.items():
        ys=[]
        extra=[]
        rownames=[]
        gn=list(FEATURES)
        for j,path in enumerate(paths):
            a=np.load(str(path).format(split),allow_pickle=False)
            if a.shape!=(int(n.sum()),) or not np.isfinite(a).all():
                raise ValueError(f"Incorrect scores at {path}")
            z,mu,sd=norm(a,start,n,r)
            pct=(blend.midrank(a,r)-.5)/n[r]
            ys.extend([z,np.maximum(z,0),np.log(np.clip(pct,1e-4,1)/np.clip(1-pct,1e-4,1)).astype("f")*.5])
            rownames.extend([f"z{j}",f"z_pos{j}",f"logit_rank{j}"])
            extra.extend([mu,sd,np.maximum.reduceat(z,start),np.add.reduceat(z*z*z,start)/n])
            gn.extend([f"mean{j}",f"std{j}",f"peak_z{j}",f"skew{j}"])
        # Per-feed disagreements are predictors of the latent number of clicks.
        for j in (1,2):
            diff=ys[0]-ys[3*j]
            extra.append(np.sqrt(np.add.reduceat(diff*diff,start)/n))
            gn.append(f"disagreement{j}")
        m=np.log1p(n.astype("f"))-4.1
        h=np.log1p(t["H"].to_numpy().astype("f"))-4.5
        known=(t["user_id"].to_numpy()>0).astype("f")
        for nm,c in (("lnM",m),("lnH",h),("known",known)):
            ys.extend([ys[0]*c[r],(ys[3]-ys[0])*c[r],cols[5]*c[r],cols[6]*c[r]])
            rownames.extend([f"{nm}_primary",f"{nm}_teacher_diff",f"{nm}_cos",f"{nm}_history"])
        feat=np.column_stack(ys).astype("f")
        gate=np.column_stack([meta,*extra]).astype("f")
        if not np.isfinite(feat).all() or not np.isfinite(gate).all():raise ValueError("Nonfinite features")
        np.save(folder/f"{family}-row.npy",feat)
        np.save(folder/f"{family}-gate.npy",gate)
        (folder/f"{family}.json").write_text(json.dumps(dict(common=ROW_NAMES,rows=rownames,gate=gn,
          sources=[str(p).format(split) for p in paths],source_hashes=[blend.sha256(Path(str(p).format(split))) for p in paths]),indent=2)+"\n")
        print(split,family,feat.shape,gate.shape,flush=True)


if __name__=="__main__":
    for split in ("val","test"):prepare(split)

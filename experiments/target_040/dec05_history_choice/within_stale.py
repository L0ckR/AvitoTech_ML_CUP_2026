"""Transfer older-history changes in the conditional ordering of items within categories."""
import json

import numpy as np

from ..dec04_readout.ridge import score,zscore
from ..dec04_stack import scores
from ..dec05_archived_adapters.replay import OUT as ARCHIVE
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_expand.checkpoint import STUDENT
from ..dec05_student_stale_category.evaluate import nearest
from ..dec05_student_stale_category.infer import OUT
from ..dec05_student_views.evaluate import OUT as STUDENT_VIEWS
from ..fdx_pilot import blend

DEST=OUT/"conditional-items"


def condition(x,order,off,sz):
    a=x[order].astype("f8")
    hi=np.maximum.reduceat(a,off)
    repeat=np.repeat(hi,sz)
    den=hi+np.log(np.add.reduceat(np.exp(a-repeat),off))
    v=np.empty_like(a)
    v[order]=a-np.repeat(den,sz)
    return v,den


def item_changes(split,tab):
    n,g,_,cell,depth=nearest(split,tab)
    order=np.argsort(cell,kind="stable")
    off=np.r_[0,np.flatnonzero(np.diff(cell[order]))+1]
    sz=np.diff(np.r_[off,len(cell)])
    parent=np.load(STUDENT/f"source-{split}.npy")
    raw=np.load(OUT/f"raw-{split}.npy")
    between=np.load(OUT/f"student-skip-{split}.npy")
    fixed_cond,fixed_den=condition(between,order,off,sz)
    raw_cond,_=condition(raw,order,off,sz)
    change={}
    report={}
    for arm in ("skip","trim"):
        delta=np.zeros(len(cell),"f8")
        for k,lo,hi in ((8,8,32),(32,32,256)):
            view=np.load(OUT/f"{arm}{k}-{split}.npy")
            view_cond,_=condition(view,order,off,sz)
            mask=(depth>=lo)&(depth<hi)
            delta[mask]=.5*(view_cond[mask]-raw_cond[mask])
        # Normalize the revised conditional distribution separately for each category.
        new_cond,_=condition(fixed_cond+delta,order,off,sz)
        candidate=(between+new_cond-fixed_cond).astype("f4")
        _,new_den=condition(candidate,order,off,sz)
        err=float(np.abs(new_den-fixed_den).max())
        if err>1e-5 or not np.isfinite(candidate).all():raise ValueError("Category mass changed")
        change[arm]=zscore(candidate,n)-zscore(between,n)
        report[arm]={"max_log_category_mass_error":err,"max_logit_change":float(abs(candidate-between).max())}
    return n,parent,between,change,report


def main():
    DEST.mkdir(exist_ok=True,parents=True)
    receipt=json.loads((OUT/"stochastic.json").read_text())
    arch=STUDENT_VIEWS/"stochastic-archive"
    archive_receipt=json.loads((arch/"verified/results.json").read_text())
    v,g,labels,t,kt,masks,_=split_data()
    u,f,y=v["user_id"].to_numpy(),v["feed_id"].to_numpy(),labels["target"].to_numpy()
    rep={"share":.125,"ordering":"half shift in log p(item | category), renormalized exactly within each category",
         "scope":"common-panel bounded A5 as the only source of new predictions; secondary archive comparison uses historical full train",
         "bounded":{},"archive":{}}
    for split,tab in (("val",v),("test",t)):
        n,parent,between,change,rep[split+"_mass"]=item_changes(split,tab)
        mc=zscore(np.load(arch/f"log_mean_probability-{split}.npy"),n)-zscore(np.load(arch/f"deterministic-{split}.npy"),n)
        for mode in (("oof","temporal") if split=="val" else ("test",)):
            strict=np.load(OUT/f"stochastic-skip-{mode}.npy")
            old=zscore(np.load(ARCHIVE/f"{mode}.npy"),n)+.125*mc
            for name,base in (("bounded",strict),("archive",old)):
                prior=base if name=="bounded" else base+.125*(zscore(between,n)-zscore(parent,n))
                vals={"parent":base,"category":prior,**{a:prior+.125*d for a,d in change.items()}}
                if mode=="test":
                    rebuilt=blend.serialize_submission(DEST/f"{name}-reference.parquet",base,kt,blend.TEMPLATE)
                    original=(receipt if name=="bounded" else archive_receipt)["submission"]["sha256"]
                    if rebuilt["sha256"]!=original:raise ValueError("Rebuilt parent hash differs")
                    rep[name]["parent_sha"]=rebuilt["sha256"]
                    rep[name]["submission"]=blend.serialize_submission(DEST/f"{name}-items.parquet",vals["skip"],kt,blend.TEMPLATE)
                    continue
                mask=masks["all" if mode=="oof" else "late"]
                per={k:score(n,y,b)[mask] for k,b in vals.items()}
                met={}
                for k,arr in vals.items():
                    official,sig=scores.official_report(labels,arr,v,g,{"held":mask})
                    np.testing.assert_allclose(per[k].mean(),official["held"],rtol=0.,atol=2e-10)
                    met[k]=official["held"]
                published=receipt["metrics"][mode]["skip"]["wave"] if name=="bounded" else archive_receipt[mode]["fixed"]
                np.testing.assert_allclose(met["parent"],published,rtol=0.,atol=2e-10)
                for a,b in (("skip","trim"),("skip","category"),("skip","parent")):
                    met[a+"_minus_"+b]=blend.pair(per[a],per[b],u[mask],f[mask])
                rep[name][mode]=met
                rep["organizer"]=sig
    (DEST/"results.json").write_text(json.dumps(rep,indent=2,allow_nan=False)+"\n")
    for name in ("bounded","archive"):
        print(name,rep[name]["oof"]["skip"],rep[name]["temporal"]["skip"],rep[name]["submission"]["sha256"],flush=True)


if __name__=="__main__":main()

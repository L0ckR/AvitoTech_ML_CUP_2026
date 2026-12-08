"""Spend 98,304 supervised slates on new versus already seen buyers, matched to test."""
import argparse
import gc
import json

import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds
from avito_ranker.model.config import RankerConfig
from avito_ranker.model.inputs import InputView

from ..dec04_readout.ridge import score,zscore
from ..dec04_stack import scores
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_teacher_gate.student import export_predictions
from ..fdx_pilot import blend
from . import train
from .checkpoint import FILES,STUDENT,cells
from .panel import NATIVE,OUT,SEED,digest

DEST=OUT/"large-new-buyers"
COUNT=98304
ARMS=("seen","fresh")


def build():
    DEST.mkdir(exist_ok=True,parents=True)
    tab=read_feeds("train")
    test=read_feeds("test")
    with np.load(NATIVE/"panel-context-gaps.npz") as p:
        roster,prob=p["roster"],p["prob"]
    used=np.load(NATIVE/"distilled/source-fidx.npy")
    with np.load(OUT/"paired.npz") as p:
        cal=p["calibration"]
    uid,n,h,ts=(tab[x].to_numpy() for x in ("user_id","M","H","timestamp"))
    if len(used)!=427302 or len(roster)!=630241 or not np.isin(used,roster).all():
        raise ValueError("Unexpected source roster")
    avoid=np.r_[test["user_id"].to_numpy(),read_feeds("val")["user_id"].to_numpy(),uid[cal]]
    ok=~np.isin(uid[roster],avoid[avoid>0]) & ~np.isin(roster,cal)
    seen=np.isin(roster,used)
    known=uid[used][uid[used]>0]
    fresh=~seen & ~np.isin(uid[roster],known)
    cell=cells(tab)[roster]
    day=(ts[roster]-ts[roster].min())//86400
    strat=(((day*512+n[roster])*5+np.digitize(h[roster],[1,8,32,128]))*2+(uid[roster]>0))*6+np.minimum((prob*5).astype("i4"),5)
    rng=np.random.default_rng(SEED+980)
    pools=[]
    for arm in (seen,fresh):
        order=rng.permutation(np.flatnonzero(ok&arm))
        order=order[np.argsort(strat[order],kind="stable")]
        groups,off,sz=np.unique(strat[order],return_index=True,return_counts=True)
        pools.append({c:order[a:a+m] for c,a,m in zip(groups,off,sz,strict=True)})
    paired=[]
    for c in sorted(pools[0].keys() & pools[1].keys()):
        x,y=pools[0][c],pools[1][c]
        m=min(len(x),len(y))
        paired.append(np.column_stack((x[:m],y[:m])))
    pairs=np.concatenate(paired)
    ids=pairs[:,1]
    demand=np.bincount(cells(test),minlength=80)/test.height
    cap=np.bincount(cell[ids],minlength=80)
    quota=np.minimum(np.floor(demand*COUNT).astype(int),cap)
    if cap.sum()<COUNT:
        raise ValueError("Too few matched pairs")
    while quota.sum()<COUNT:
        quota[np.argmax(np.where(quota<cap,demand*COUNT-quota,-np.inf))]+=1
    # Within each inference-like cell prefer exploratory feeds. A jitter below
    # one tenth of a probability point only breaks near ties.
    priority=prob[pairs].mean(axis=1)+rng.uniform(0,.001,len(ids))
    chosen=[]
    for c in np.flatnonzero(quota):
        ix=np.flatnonzero(cell[ids]==c)
        chosen.append(ix[np.argsort(-priority[ix])[:quota[c]]])
    a,b=pairs[np.concatenate(chosen)].T
    np.testing.assert_array_equal(strat[a],strat[b])
    np.testing.assert_array_equal(cell[a],cell[b])
    panels={"seen":roster[a],"fresh":roster[b],"calibration":cal}
    if np.isin(uid[panels["fresh"]][uid[panels["fresh"]]>0],known).any():
        raise ValueError("A known fresh buyer was used in the original student")
    rec={"pairs":COUNT,"raw_train":tab.height,"student_fit":len(used),"source_roster":len(roster),
         "source_sha":digest(roster),"source_fit_sha":digest(used),"eligible_pairs":len(pairs),
         "rows_per_arm":int(n[roster[b]].sum()),"test_cell_total_variation":float(abs(quota/COUNT-demand).sum()/2),
         "mean_exploration":{k:float(prob[ix].mean()) for k,ix in zip(ARMS,(a,b),strict=True)},
         "match":["exact slate length","source day","history depth bin","known buyer","exploration quintile"],
         "target":"test distribution of slate length, depth, and known buyer, then highest exploration",
         "sha":{a:digest(v) for a,v in panels.items()}}
    if (DEST/"panel.json").exists() and json.loads((DEST/"panel.json").read_text())!=rec:
        raise ValueError("The training panel digest has changed")
    np.savez(DEST/"paired.npz",**panels)
    (DEST/"panel.json").write_text(json.dumps(rec,indent=2)+"\n")
    print(rec,flush=True)


def evaluate():
    import lightgbm as lgb
    from ..dec05_history_choice.evaluate import teacher_members
    from ..dec05_student_views.evaluate import ANCHOR,SOURCE,OUT as mcroot
    from ..dec05_teacher_gate.trees import matrix,OUT as tree_dir
    v,g,labels,t,kt,masks,_=split_data()
    u,f,y=v["user_id"].to_numpy(),v["feed_id"].to_numpy(),labels["target"].to_numpy()
    mc=mcroot/"stochastic-bounded"
    rec={"panel":json.loads((DEST/"panel.json").read_text()),"fixed_share":.125}
    ref=json.loads((mc/"verified/results.json").read_text())
    tree=lgb.Booster(model_file=str(tree_dir/"residual.lgb"))
    for split,tab in (("val",v),("test",t)):
        n=tab["M"].to_numpy()
        predictions={arm:np.load(DEST/f"{arm}-{split}.npy") for arm in ARMS}
        parent=np.load(STUDENT/f"source-{split}.npy")
        x,tn,native,fields,rows=matrix(split,tab,teacher_members(split))
        np.testing.assert_array_equal(tn,n)
        np.testing.assert_array_equal(rows,np.arange(len(rows)))
        if tree.feature_name()!=fields:raise ValueError("Invalid tree inputs")
        residual=zscore(native+tree.predict(x,num_threads=2).astype("f4"),n)-zscore(native,n)
        del x
        early=np.load(SOURCE/f"early-{split}.npy")
        drop=zscore(np.load(mc/f"log_mean_probability-{split}.npy"),n)-zscore(np.load(mc/f"deterministic-{split}.npy"),n)
        for mode in (("oof","temporal") if split=="val" else ("test",)):
            inc=.875*zscore(np.load(ANCHOR/f"{mode}.npy"),n)+.125*zscore(zscore(early,n),n)+.125*residual
            inc=inc+.125*drop
            versions={"incumbent":inc,"initial":parent,**predictions}
            versions.update({arm+"_fixed":inc+.125*(zscore(p,n)-zscore(parent,n)) for arm,p in predictions.items()})
            if mode=="test":
                rec["submission"]=blend.serialize_submission(DEST/"submission.parquet",versions["fresh_fixed"],kt,blend.TEMPLATE)
                break
            mask=masks["all" if mode=="oof" else "late"]
            per={k:score(n,y,b)[mask] for k,b in versions.items()}
            met={}
            for name,b in versions.items():
                org,sig=scores.official_report(labels,b,v,g,{"held":mask})
                np.testing.assert_allclose(per[name].mean(),org["held"],atol=2e-10,rtol=0.)
                met[name]=org["held"]
            np.testing.assert_allclose(met["incumbent"],ref[mode]["fixed"],atol=2e-10,rtol=0.)
            for a,b in (("fresh","seen"),("fresh_fixed","seen_fixed"),("fresh_fixed","incumbent")):
                met[a+"_minus_"+b]=blend.pair(per[a],per[b],u[mask],f[mask])
            rec[mode]=met
            rec["scorer"]=sig
    (DEST/"results.json").write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel-only",action="store_true")
    args=parser.parse_args()
    if args.panel_only or not (DEST/"panel.json").is_file():build()
    if not args.panel_only:
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("high")
        device=torch.device("cuda")
        _,total=torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction(2.35*1024**3/total)
        checkpoint=torch.load(FILES["source"],map_location="cpu",weights_only=True,mmap=True)
        cfg=RankerConfig.from_dict(checkpoint["config"])
        bare=InputView(tuple(c for c in cfg.view.columns if c.file.startswith("ctx_")))
        if not all((DEST/f"{arm}.pt").is_file() for arm in ARMS):
            train.train(cfg,bare,checkpoint["model"],device,DEST,ARMS,initial_path=FILES["source"])
        gc.collect()
        torch.cuda.empty_cache()
        export_predictions(cfg,bare,device,DEST,ARMS)
        evaluate()

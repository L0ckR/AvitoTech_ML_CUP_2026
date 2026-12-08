"""Evaluate fixed weights for the graph-rich and popularity-light neural ranking views."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import polars as pl

from evaluate import write_submission
from neural_prepare import write_json
from .. import validation
from ..swing.measure import ndcg
from ..warm_adaptation.run import within_feed
from . import peers, pool
from .folds import save_frame


def run(args):
    split = args.split
    spec = {"graph":(args.graph,args.graph_step), "light":(args.light,args.light_step)}
    members = [(name,str(root),str(n)) for name,(root,n) in spec.items()]
    for name, folder in (("graph",args.graph_fold),("light",args.light_fold)):
        if folder is not None:
            members.append((name+"_adapted",str(folder),"adapted"))
    frame, values, starts, m, lineage = peers.read(split,members,args.raw)
    proof = {name:dict(step=lineage[name]["step"],model_sha=lineage[name]["weights_sha"],val_sha=lineage[name]["val_sha"])
             for name in spec}
    f = frame["feed_id"].to_numpy()
    off = np.r_[starts,len(f)]
    columns = {name:values[:,i] for i,(name,_,_) in enumerate(members)}
    for name in spec:
        adapted = name+"_adapted"
        if adapted in columns:
            columns[name] = within_feed(.5*(columns[name]+columns[adapted]),off)
            proof[adapted] = lineage[adapted]
    graph,light = (columns[name] for name in spec)
    weight = np.repeat(np.where(m<50,.4,.2).astype("f4"),m)
    scores = dict(graph=graph,light=light,constant=(.8*graph+.2*light).astype("f4"),
                  conditional=((1-weight)*graph+weight*light).astype("f4"))
    identity = dict(sources=proof,rule="mean of within-feed z-scores, light weight .4 if M<50 else .2")
    sha = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    folder = Path(".cache/target040/view-pools") / (args.name or f"g{args.graph_step}-l{args.light_step}")
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/f"{split}.parquet"
    table = frame.select(pool.KEYS).with_columns(pl.Series("score",scores["conditional"]))
    if split == "test":
        validation_meta = json.loads((folder/"val.json").read_text())
        if validation_meta["model_sha256"]!=sha or validation_meta["prediction_sha256"]!=pool.digest(folder/"val.parquet"):
            raise ValueError("View ensemble differs from its own validation recipe")
        tmp = path.with_suffix(".partial")
        write_submission(table,args.raw/"sample_submission.parquet",tmp)
        tmp.replace(path)
    else:
        save_frame(table,path)
    write_json(path.with_suffix(".json"),dict(model_sha256=sha,prediction_sha256=pool.digest(path),rows=len(f)))
    if split == "test":
        print(path,pool.digest(path),flush=True)
        return
    y,t,u = [frame[k].to_numpy() for k in ("target","timestamp","user_id")]
    values = {k:ndcg(f,y,s) for k,s in scores.items()}
    original = pl.DataFrame({"feed_id":f[starts]}).join(
        pl.read_parquet(validation.ARCHIVE,columns=["feed_id","issued_swa512"]),on="feed_id",
        how="left",validate="1:1",maintain_order="left")["issued_swa512"].to_numpy()
    waves = {}
    for wave,mask in (("all",np.ones(len(starts),bool)),("early",(t[starts]>validation.FIT_END)&(t[starts]<=validation.TUNE_END)),
                      ("late",t[starts]>validation.TUNE_END)):
        vals = {k:a[mask] for k,a in values.items()}
        pairs = [("constant","graph"),("conditional","constant"),("conditional","graph")]
        if wave!="all":
            vals["issued_swa512"] = original[mask]
            pairs.append(("conditional","issued_swa512"))
        if mask.sum()!=validation.EXPECTED[wave][0] or not all(np.isfinite(a).all() for a in vals.values()):
            raise ValueError("Invalid view-pool evaluation wave")
        waves[wave] = dict(feeds=int(mask.sum()),ndcg={k:float(v.mean()) for k,v in vals.items()},
                           paired={a+"_minus_"+b:pool.pair(vals[a],vals[b],u[starts][mask],f[starts][mask]) for a,b in pairs})
    report = dict(identity=identity,model_sha=sha,validation_sha=pool.digest(path),waves=waves)
    tag = args.name or f"{args.graph_step}-{args.light_step}"
    write_json(Path(__file__).with_name(f"views-{tag}.json"),report)
    print({w:v["ndcg"] for w,v in waves.items()},flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split",choices=("val","test"))
    p.add_argument("--graph-step",type=int,required=True)
    p.add_argument("--light-step",type=int,required=True)
    p.add_argument("--graph",type=Path,default=Path(".cache/target040/graph192-601"))
    p.add_argument("--light",type=Path,default=Path(".cache/target040/light192-907"))
    p.add_argument("--graph-fold",type=Path,help="Add the equal-weight buyer-fold adaptation to the graph branch")
    p.add_argument("--light-fold",type=Path,help="Add the equal-weight buyer-fold adaptation to the light branch")
    p.add_argument("--name",help="Separate result name for an adapted view experiment")
    p.add_argument("--raw",type=Path,default=Path(".cache/target040/raw/competition"))
    args = p.parse_args()
    if (args.graph_fold or args.light_fold) and not args.name:
        p.error("A new name is required for an adapted view")
    if args.name and not re.fullmatch("[a-zA-Z0-9_-]+",args.name):
        p.error("Use a plain experiment name")
    run(args)

"""Fit LambdaMART corrections to four source rankers on the training buyers of each gate."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from avito_ranker.data import flatten
from scipy.special import softmax

from evaluate import write_submission
from neural_prepare import write_json
from .. import validation
from ..promotion import composition
from ..reference_inputs import adapter_features, residual_trees
from ..swing.measure import ndcg
from ..warm_adaptation.run import within_feed
from . import folds, pool, segments, slate_mixture


SHRINK = .5
EXPERTS = ["graph", "light", "gru", "r02"]


def inputs(args, split):
    ref = json.loads((args.mixture/"report.json").read_text())
    order = [*EXPERTS[:3], "adapter", *sorted(k for k in ref["sources"] if k.startswith("adapter_"))]
    if "graph_peer" in ref["sources"]:
        order.append("graph_peer")
    members = [(k,ref["sources"][k]["root"],str(ref["sources"][k]["step"])) for k in order]
    frame,experts,adapted,off,_,_,proof = slate_mixture.design(split,args.raw,members)
    if proof!=ref["sources"] or ref["expert_names"]!=EXPERTS:
        raise ValueError("The tree experiment needs the validated rankers and adapters")
    extras = adapter_features.OUT/(split+".parquet")
    catalog = adapter_features.OUT/"receipt.json"
    if pool.digest(extras)!=json.loads(catalog.read_text())["splits"][split]["sha256"]:
        raise ValueError("The stored audience features changed")
    static = residual_trees.slate_features(frame,split).join(pl.read_parquet(extras),on=pool.KEYS,
                                                             validate="1:1",how="left",maintain_order="left")
    names = [*residual_trees.NAMES,*residual_trees.SEQ,*adapter_features.NAMES]
    if static.null_count().to_numpy().any() or len(set(names))!=len(names):
        raise ValueError("Missing or duplicated context columns")
    x = np.empty((len(frame),len(EXPERTS)+len(names)),"f4")
    x[:,:len(EXPERTS)] = experts
    x[:,len(EXPERTS):] = static.select(names).to_numpy()
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite ranking features")
    weights = [softmax(np.log(ref["prior"])+np.asarray(row["models"]["constant_ce"]["beta"])[0])
               for row in ref["weights"]]
    identity = dict(mixture_report=pool.digest(args.mixture/"report.json"),sources=proof,
                    audience_receipt=pool.digest(catalog),features=EXPERTS+names,fold_weights=[w.tolist() for w in weights],
                    rounds=residual_trees.ROUNDS,parameters=residual_trees.PARAMS,shrinkage=SHRINK,
                    lgb_version=lgb.__version__)
    if args.target_mix:
        target=composition.strata(segments.segments("test"))
        identity["target_mix"]=dict(test_counts=np.bincount(target,minlength=18).tolist(),
                                    exposure_receipt=pool.digest(segments.EXPOSURE/"receipt.json"))
    if args.mean_views:
        identity["score_tree_fraction"]=.5
    return frame,experts,adapted,off,x,weights,ref,identity


def fit_tree(x, y, sizes, initial, use, names, threads, mass=None):
    rows=np.repeat(use,sizes)
    count=len(names)
    ds=lgb.Dataset(x[rows,:count],label=y[rows],group=sizes[use],init_score=initial[rows],
                   weight=mass,feature_name=names)
    return lgb.train(dict(residual_trees.PARAMS,num_threads=threads),ds,num_boost_round=residual_trees.ROUNDS)


def importance(cells,target,sizes,train,seed):
    source=np.bincount(cells[train],minlength=len(target))
    if np.any((target>0)&(source==0)):
        raise ValueError("A target stratum has no training feed")
    ratio=(target/target.sum())/(source/source.sum()).clip(1e-12)
    per_feed=ratio[cells[train]]
    np.testing.assert_allclose(np.bincount(cells[train],weights=per_feed,minlength=len(target))/train.sum(),
                               target/target.sum(),atol=1e-12)
    shuffled=np.random.default_rng(seed).permutation(per_feed)
    masses={"context":np.repeat(per_feed,sizes[train]),"shuffled":np.repeat(shuffled,sizes[train])}
    proof=dict(training_counts=source.tolist(),ratio=ratio.tolist(),effective_feeds=float(per_feed.sum()**2/(per_feed@per_feed)))
    return masses,proof


def train(args):
    frame,experts,adapted,off,x,weights,ref,identity=inputs(args,"val")
    f,u,t,y=[frame[k].to_numpy() for k in ("feed_id","user_id","timestamp","target")]
    start,sizes=off[:-1],np.diff(off)
    adapter=Path(ref["sources"]["adapter"]["root"])
    held_table=pl.read_parquet(adapter/"oof.parquet",columns=[*pool.KEYS,"fold"])
    if not held_table.select(pool.KEYS).equals(frame.select(pool.KEYS)):
        raise ValueError("Trees and neural fine-tunes must score the same held buyers")
    labels=held_table["fold"].to_numpy()[start]
    test_users=flatten.read_feeds("test")["user_id"].to_numpy()
    banned=np.isin(u[start],np.unique(test_users[test_users>0]))
    if args.target_mix:
        table=segments.segments("val")
        if not np.array_equal(table["feed_id"].to_numpy(),f[start]):
            raise ValueError("The density-ratio strata do not align with the training feeds")
        cells=composition.strata(table)
        target=np.asarray(identity["target_mix"]["test_counts"])
        arms={"uniform":x.shape[1],"shuffled":x.shape[1],"context":x.shape[1]}
        if args.mean_views:
            arms={"experts":len(EXPERTS),"context":x.shape[1]}
    else:
        arms={"experts":len(EXPERTS),"context":x.shape[1]}
    scores={k:np.full(len(frame),np.nan,"f4") for k in ("base",*arms)}
    states=[]
    for k,(note,w) in enumerate(zip(ref["weights"],weights,strict=True)):
        train=(labels!=k)&~banned
        held=labels==k
        if (folds.fingerprint(f[start][train])!=note["train_sha"] or
                folds.fingerprint(f[start][held])!=note["held_sha"]):
            raise ValueError("Tree and gate buyer folds differ")
        apply=np.repeat(held,sizes)
        initial=(experts@w).astype("f4")
        scores["base"][apply]=initial[apply]
        state=dict(fold=k,train_sha=note["train_sha"],held_sha=note["held_sha"],models={})
        mass={}
        if args.target_mix:
            mass,state["importance"]=importance(cells,target,sizes,train,61019+k)
        for arm,count in arms.items():
            model=fit_tree(x,y,sizes,initial,train,identity["features"][:count],args.threads,mass.get(arm))
            path=args.run/f"{arm}-{k}.txt"
            temp=path.with_suffix(".partial")
            model.save_model(str(temp))
            temp.replace(path)
            state["models"][arm]=pool.digest(path)
            residual=model.predict(x[apply,:count],raw_score=True,num_threads=args.threads)
            scores[arm][apply]=initial[apply]+SHRINK*residual
        states.append(state)
        print("fold",k,int(train.sum()),int(held.sum()),flush=True)
    if not all(np.isfinite(v).all() for v in scores.values()):
        raise ValueError("Incomplete held tree forecasts")
    if args.mean_views:
        scores["mean_trees"]=.5*(scores["context"]+scores["experts"])
    selected="mean_trees" if args.mean_views else "context"
    scores={k:.5*(adapted+within_feed(v,off)) for k,v in scores.items()}
    reference=args.mixture/"val.parquet"
    if pool.digest(reference)!=ref["val_sha"]:
        raise ValueError("The earlier mixture validation file changed")
    original=pool.join_exact(frame.select(pool.KEYS),reference,"half_constant_ce","origin")
    np.testing.assert_allclose(scores["base"],original["origin"].to_numpy(),rtol=0.,atol=2e-6)
    value={k:ndcg(f,y,v) for k,v in scores.items()}
    pairs=(("experts","base"),("context","experts"),("context","base"))
    if args.target_mix:
        pairs=(("uniform","base"),("context","uniform"),("context","shuffled"),("shuffled","uniform"))
    if args.mean_views:
        pairs=(("mean_trees","experts"),("mean_trees","context"),("mean_trees","base"))
    waves={}
    for wave,mask in (("all",np.ones(len(start),bool)),("early",(t[start]>validation.FIT_END)&(t[start]<=validation.TUNE_END)),
                      ("late",t[start]>validation.TUNE_END)):
        if mask.sum()!=validation.EXPECTED[wave][0]:
            raise ValueError("Unexpected evaluation wave")
        waves[wave]=dict(feeds=int(mask.sum()),ndcg={k:float(v[mask].mean()) for k,v in value.items()},
            paired={a+"_minus_"+b:pool.pair(value[a][mask],value[b][mask],u[start][mask],f[start][mask])
                    for a,b in pairs})
        if args.target_mix:
            cluster=np.where(u[start]>0,u[start].astype("i8"),-1-f[start].astype("i8"))
            target_cells=np.repeat(np.arange(len(target)),target)
            waves[wave]["test_mix"]={a+"_minus_"+b:composition.standardize(value[a][mask],value[b][mask],
                        cells[mask],cluster[mask],target_cells) for a,b in pairs}
    path=args.run/"val.parquet"
    folds.save_frame(frame.select(pool.KEYS).with_columns(pl.Series("score",scores[selected])),path)
    identity["folds"]=states
    model_sha=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    report=dict(identity=identity,waves=waves,model_sha=model_sha,val_sha=pool.digest(path),
                training="Only source-trained forecasts and input features enter the tree. Fold adapters enter after prediction.")
    write_json(args.run/"recipe.json",report)
    write_json(Path(__file__).with_name(args.run.name+".json"),report)
    print({k:v["ndcg"] for k,v in waves.items()},flush=True)


def chronological(args):
    frame,experts,_,off,x,_,_,identity=inputs(args,"val")
    gate=json.loads(args.temporal_gate.read_text())
    proof={k:v for k,v in identity["sources"].items() if not k.startswith("adapter")}
    if gate["source_ranks"]!=proof:
        raise ValueError("The earlier gate and new trees need the same source-only forecasts")
    start,sizes=off[:-1],np.diff(off)
    f,u,t=[frame[k].to_numpy()[start] for k in ("feed_id","user_id","timestamp")]
    y=frame["target"].to_numpy()
    held=t>validation.FIT_END
    test_users=flatten.read_feeds("test")["user_id"].to_numpy()
    excluded=np.unique(np.r_[u[held],test_users])
    use=~held&~np.isin(u,excluded[excluded>0])
    fit_sha=hashlib.sha256(np.sort(f[use]).astype("<i4").tobytes()).hexdigest()
    if fit_sha!=gate["train_sha"] or int(use.sum())!=7492:
        raise ValueError("Temporal tree training differs from the held gate")
    held_rows=np.repeat(held,sizes)
    table=frame.filter(pl.Series(held_rows))
    held_off=np.r_[0,np.cumsum(sizes[held])]
    adapters=[(args.temporal_adapter,gate["temporal_held_sha"],gate["temporal_adapter_sha"])]
    if "companion" in gate:
        c=gate["companion"]
        adapters.append((Path(c["root"]),c["held_sha"],c["weights"]))
    values=[]
    for i,(root,sha,weight_sha) in enumerate(adapters):
        path=root/"held.parquet"
        training=json.loads((root/"validation.json").read_text())
        if (training["training"]["fit_feed_sha"]!=fit_sha or pool.digest(path)!=sha or
                pool.digest(root/"adapted.pt")!=weight_sha):
            raise ValueError("Temporal adapter predictions disagree with their earlier fit")
        col=f"temporal_{i}"
        table=pool.join_exact(table,path,"adapted",col)
        values.append(within_feed(table[col].to_numpy(),held_off))
    adapted=values[0] if len(values)==1 else within_feed(np.mean(values,axis=0),held_off)
    initial=(experts@np.asarray(gate["weights"])).astype("f4")
    score={"base":initial[held_rows]}
    arms={"experts":len(EXPERTS),"context":x.shape[1]}
    mass,weight_proof={},{}
    if args.target_mix:
        strata=segments.segments("val")
        if not np.array_equal(strata["feed_id"].to_numpy(),f):
            raise ValueError("The temporal buyer roster and density-ratio strata differ")
        target=np.asarray(identity["target_mix"]["test_counts"])
        mass,weight_proof=importance(composition.strata(strata),target,sizes,use,61019)
        arms.update(uniform=x.shape[1],shuffled=x.shape[1])
    for arm,count in arms.items():
        model=fit_tree(x,y,sizes,initial,use,identity["features"][:count],args.threads,mass.get(arm))
        score[arm]=(score["base"]+SHRINK*model.predict(x[held_rows,:count],raw_score=True,num_threads=args.threads)).astype("f4")
    if args.target_mix:
        score["mean_trees"]=.5*(score["experts"]+score["context"])
    metrics={k:ndcg(table["feed_id"].to_numpy(),table["target"].to_numpy(),
                     .5*(adapted+within_feed(v,held_off))) for k,v in score.items()}
    archived=pl.DataFrame(dict(feed_id=f[held])).join(pl.read_parquet(validation.ARCHIVE,columns=["feed_id","issued_swa512"]),
                            on="feed_id",validate="1:1",how="left",maintain_order="left")
    if archived["issued_swa512"].null_count():
        raise ValueError("Incomplete temporal incumbent")
    metrics["issued_swa512"]=archived["issued_swa512"].to_numpy()
    pairs=[("context","experts"),("experts","base"),("context","base"),("context","issued_swa512")]
    if args.target_mix:
        pairs.extend([("context","uniform"),("context","shuffled"),("shuffled","uniform"),
                      ("mean_trees","context"),("mean_trees","experts")])
    waves={}
    for name,mask in (("early",t[held]<=validation.TUNE_END),("late",t[held]>validation.TUNE_END),
                      ("both",np.ones(held.sum(),bool))):
        if abs(metrics["base"][mask].mean()-gate["waves"][name]["ndcg"]["half_learned"])>1e-10:
            raise ValueError("The earlier neural benchmark is not reproduced")
        waves[name]=dict(feeds=int(mask.sum()),ndcg={k:float(v[mask].mean()) for k,v in metrics.items()},
            paired={a+"_minus_"+b:pool.pair(metrics[a][mask],metrics[b][mask],u[held][mask],f[held][mask])
                    for a,b in pairs})
    result=dict(training_feeds=int(use.sum()),training_sha=fit_sha,gate_sha=pool.digest(args.temporal_gate),
                parameters=identity["parameters"],rounds=identity["rounds"],features=identity["features"],shrinkage=SHRINK,waves=waves)
    if args.target_mix:
        result["importance"]=dict(**weight_proof,**identity["target_mix"])
        uniform=json.loads(Path(__file__).with_name("tree-"+args.temporal_gate.name).read_text())
        for name,v in waves.items():
            if abs(v["ndcg"]["uniform"]-uniform["waves"][name]["ndcg"]["context"])>1e-10:
                raise ValueError("Temporal uniform control differs on the same buyers")
    suffix="-target-mix" if args.target_mix else ""
    write_json(Path(__file__).with_name("tree-"+args.temporal_gate.stem+suffix+".json"),result)
    print({k:v["ndcg"] for k,v in waves.items()},flush=True)


def test(args):
    ref=json.loads((args.run/"recipe.json").read_text())
    frame,experts,adapted,off,x,weights,_,identity=inputs(args,"test")
    expected=dict(ref["identity"])
    states=expected.pop("folds")
    if expected!=identity or pool.digest(args.run/"val.parquet")!=ref["val_sha"]:
        raise ValueError("Test base differs from the held mixture")
    branches=[]
    for state,w in zip(states,weights,strict=True):
        initial=(experts@w).astype("f4")
        parts=[]
        views=("context","experts") if args.mean_views else ("context",)
        for arm in views:
            path=args.run/f"{arm}-{state['fold']}.txt"
            if pool.digest(path)!=state["models"][arm]:
                raise ValueError("Test tree changed since the fold prediction")
            model=lgb.Booster(model_file=str(path))
            residual=model.predict(x[:,:model.num_feature()],raw_score=True,num_threads=args.threads)
            parts.append((initial+SHRINK*residual).astype("f4"))
        score=np.mean(parts,axis=0) if args.mean_views else parts[0]
        branches.append(within_feed(score,off))
    result=.5*(adapted+within_feed(np.mean(branches,axis=0),off))
    dest=args.run/"test.parquet"
    temp=dest.with_suffix(".partial")
    write_submission(frame.select(pool.KEYS).with_columns(pl.Series("score",result)),args.raw/"sample_submission.parquet",temp)
    temp.replace(dest)
    write_json(dest.with_suffix(".json"),dict(model_sha256=ref["model_sha"],prediction_sha256=pool.digest(dest),
                                              matching_val_sha=ref["val_sha"],rows=len(frame)))
    print(dest,pool.digest(dest),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("fit","test","chronological"))
    p.add_argument("--temporal-gate",type=Path,default=Path(__file__).with_name("temporal-mixture-544-finetune-512-expanded.json"))
    p.add_argument("--temporal-adapter",type=Path,default=slate_mixture.GRAPH/"finetune-512-expanded")
    p.add_argument("--mixture",type=Path,default=Path(".cache/target040/slate-mixture-544-graph-student64"))
    p.add_argument("--run",type=Path)
    p.add_argument("--target-mix",action="store_true",help="Weight training groups by observable test-to-train density ratios")
    p.add_argument("--mean-views",action="store_true",help="Give the score-only and target-weighted context trees equal weight")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--raw",type=Path,default=Path(".cache/target040/raw/competition"))
    args=p.parse_args()
    default=Path(".cache/target040/tree-mixture-544-graph-student64")
    target_path=default.with_name(default.name+"-target-mix")
    if args.mean_views and (not args.target_mix or args.action=="chronological"):
        p.error("Use --mean-views with target-weighted five-fold training or test inference")
    args.run=args.run or (target_path.with_name(target_path.name+"-mean-views") if args.mean_views else
                          target_path if args.target_mix else default)
    if args.target_mix and args.run.resolve()==default.resolve():
        p.error("Use a separate directory for target-weighted trees")
    if args.mean_views and args.run.resolve()==target_path.resolve():
        p.error("Use a separate directory to average the two tree views")
    args.run.mkdir(parents=True,exist_ok=True)
    with (args.run/(args.action+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        {"fit":train,"test":test,"chronological":chronological}[args.action](args)

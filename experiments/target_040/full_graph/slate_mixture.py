"""Fit feed-dependent weights for four frozen rankers on buyer-disjoint randomized slates."""
import argparse
import hashlib
import json
from pathlib import Path

import numba as nb
import numpy as np
import polars as pl
from avito_ranker.data import flatten
from scipy.optimize import minimize
from scipy.special import softmax

from evaluate import write_submission
from neural_prepare import write_json
from .. import validation
from ..swing.measure import ndcg
from ..warm_adaptation.run import within_feed
from . import folds, peers, pool


ROOT = Path(".cache/target040")
GRAPH = ROOT / "graph192-601"
ADAPTER = GRAPH / "folds-512-expanded"
PRIOR = np.array([.7,.12,.08,.10])
MODES = ("constant_ce","conditional_ce","constant_swap","conditional_swap")


def design(split, raw, members):
    frame, values, starts, sizes, proof = peers.read(split,members,raw)
    r02 = ROOT/"graph-pool"/f"r02-{split}.parquet"
    parity = json.loads(Path(pool.__file__).with_name("r02-parity.json").read_text())["cpu_receipts"][split]
    if pool.digest(r02)!=parity["score_sha256"]:
        raise ValueError("The r02 source differs from the validated transfer")
    frame = pool.join_exact(frame,r02,"score","r02")
    off = np.r_[starts,len(frame)]
    member_names=[name for name,_,_ in members]
    graph=values[:,0]
    if "graph_peer" in member_names:
        graph=within_feed(.5*(graph+values[:,member_names.index("graph_peer")]),off)
        frame=frame.with_columns(pl.Series("graph",graph))
    x = np.column_stack([graph,values[:,1:3],within_feed(frame["r02"].to_numpy(),off)]).astype("f8")
    feeds = flatten.read_feeds(split).select("feed_id","M","H","user_id").sort("feed_id")
    if not np.array_equal(feeds["feed_id"].to_numpy(),frame["feed_id"].to_numpy()[starts]) or not np.array_equal(feeds["M"].to_numpy(),sizes):
        raise ValueError("Misaligned feed context")
    columns = [np.log1p(sizes),np.log1p(feeds["H"].to_numpy()),feeds["user_id"].to_numpy()==0]
    names = ["log_candidates","log_history","anonymous"]
    for k,name in enumerate(("graph","light","gru","r02")):
        columns.append(np.maximum.reduceat(x[:,k],starts))
        names.append("maximum_"+name)
        if k:
            columns.append(np.add.reduceat(x[:,0]*x[:,k],starts)/sizes)
            names.append("agreement_graph_"+name)
    proof["r02"] = dict(weights=parity["source_checkpoint_sha256"])
    adapted = values[:,3]
    adapter_ids=[i for i,k in enumerate(member_names) if k=="adapter" or k.startswith("adapter_")]
    if len(adapter_ids)>1:
        rosters = [[(r["train_sha"],r["held_sha"]) for r in json.loads((Path(members[i][1])/"report.json").read_text())["folds"]]
                   for i in adapter_ids]
        if any(roster!=rosters[0] for roster in rosters[1:]):
            raise ValueError("Pooled adapters have different training or held-out buyer rosters")
        adapted = within_feed(values[:,adapter_ids].mean(axis=1),off)
    return frame,x,adapted,off,np.column_stack(columns),names,proof


@nb.njit(cache=True)
def click_loss(x, y, off, weights, train, discount, pairwise):
    grad = np.zeros_like(weights)
    total, used = 0.,0
    for g in train:
        a,b = off[g],off[g+1]
        target = y[a:b]
        positives = int(target.sum())
        if positives == 0:
            continue
        used += 1
        scores = x[a:b] @ weights[g]
        if pairwise:
            ds = np.zeros(b-a)
            ideal = 0.
            for rank in range(positives):
                ideal += 1. / np.log2(rank+2.)
            for i in range(b-a):
                if not target[i]:
                    continue
                for j in range(b-a):
                    if target[j]:
                        continue
                    importance = 10. * abs(discount[a+i]-discount[a+j]) / (ideal*(b-a))
                    margin = scores[i]-scores[j]
                    total += importance*(max(0.,-margin)+np.log1p(np.exp(-abs(margin))))
                    lam = importance/(1.+np.exp(margin))
                    ds[i] -= lam
                    ds[j] += lam
        else:
            maximum = scores.max()
            exp_score = np.exp(scores-maximum)
            denom = exp_score.sum()
            total += maximum + np.log(denom) - (target*scores).sum()/positives
            ds = exp_score/denom-target/positives
        grad[g] = ds @ x[a:b]
    return total/used,grad/used


def objective(theta, design, x, y, off, train, discount, pairwise):
    beta = theta.reshape(design.shape[1],len(PRIOR))
    w = softmax(np.log(PRIOR)+design@beta,axis=1)
    loss,dw = click_loss(x,y,off,w,train,discount,pairwise)
    dz = w*(dw-(dw*w).sum(axis=1,keepdims=True))
    penalty = np.full((len(beta),1),.002)
    penalty[0] = .0005
    return loss+.5*np.sum(penalty*beta**2),(design.T@dz+penalty*beta).ravel()


def fit(raw, folder, members, adapter, comparison):
    frame,x,adapted,off,context,names,proof = design("val",raw,members)
    f,y,t,u = [frame[k].to_numpy() for k in ("feed_id","target","timestamp","user_id")]
    start,sizes = off[:-1],np.diff(off)
    roster = pl.read_parquet(adapter/"oof.parquet",columns=[*pool.KEYS,"fold"])
    if not roster.select(pool.KEYS).equals(frame.select(pool.KEYS)):
        raise ValueError("Frozen sources and held-out adapter predict different candidates")
    kfold = roster["fold"].to_numpy()[start]
    if not np.array_equal(np.repeat(kfold,sizes),roster["fold"].to_numpy()):
        raise ValueError("One slate crosses a buyer fold")
    archive = json.loads((adapter/"report.json").read_text())
    test_u = flatten.read_feeds("test")["user_id"].to_numpy()
    forbidden = np.isin(u[start],np.unique(test_u[test_u>0]))
    discount = np.empty(len(frame),"f8")
    for a,b in zip(start,off[1:],strict=True):
        order = np.argsort(-x[a:b,0],kind="stable")
        discount[a+order] = 1/np.log2(2+np.arange(b-a))
    scores = {name:np.full(len(frame),np.nan,"f4") for name in MODES}
    weights = []
    for k,note in enumerate(archive["folds"]):
        train = np.flatnonzero((kfold!=k)&~forbidden)
        held = np.flatnonzero(kfold==k)
        if folds.fingerprint(f[start][train])!=note["train_sha"] or folds.fingerprint(f[start][held])!=note["held_sha"]:
            raise ValueError("The gate and adapter must exclude exactly the same buyers")
        mu,sd = context[train].mean(axis=0),context[train].std(axis=0).clip(.001)
        z = np.column_stack([np.ones(len(context)),((context-mu)/sd).clip(-5,5)])
        rows = np.repeat(kfold==k,sizes)
        record = dict(fold=k,train_sha=note["train_sha"],held_sha=note["held_sha"],mu=mu.tolist(),sd=sd.tolist(),models={})
        for method in MODES:
            inputs = z if method.startswith("conditional") else np.ones((len(z),1))
            initial = np.zeros(inputs.shape[1]*len(PRIOR))
            result = minimize(objective,initial,args=(inputs,x,y,off,train,discount,method.endswith("swap")),
                              jac=True,method="L-BFGS-B",options=dict(maxiter=90,gtol=2e-6,ftol=1e-10))
            if not result.success or not np.isfinite(result.fun):
                raise RuntimeError(f"Fold {k}, {method}: {result.message}")
            beta = result.x.reshape(inputs.shape[1],len(PRIOR))
            w = softmax(np.log(PRIOR)+inputs[held]@beta,axis=1)
            scores[method][rows] = (x[rows]*np.repeat(w,sizes[held],axis=0)).sum(axis=1)
            record["models"][method] = dict(beta=beta.tolist(),iterations=int(result.nit),mean_weights=w.mean(axis=0).tolist())
        weights.append(record)
        print("fold",k,len(train),len(held),flush=True)
    scores["graph"] = frame["graph"].to_numpy()
    for method in (*MODES,"graph"):
        scores["half_"+method] = .5*(adapted+within_feed(scores[method],off))
    comparator = None
    if comparison is not None:
        previous = json.loads((comparison/"report.json").read_text())
        reference = comparison/"val.parquet"
        if (pool.digest(reference)!=previous["val_sha"] or
                proof["adapter"]["held_folds"]!=previous["sources"]["adapter"]["held_folds"]):
            raise ValueError("The comparison must have verified forecasts on the same held buyers")
        joined = pool.join_exact(frame.select(pool.KEYS),reference,"half_constant_ce","previous")
        scores["previous"] = joined["previous"].to_numpy()
        comparator = dict(run=str(comparison),val_sha=previous["val_sha"],column="half_constant_ce")
    if not all(np.isfinite(s).all() for s in scores.values()):
        raise ValueError("Missing out-of-fold gate forecasts")
    metrics = {n:ndcg(f,y,s) for n,s in scores.items()}
    waves = {}
    for wave,mask in (("all",np.ones(len(start),bool)),("early",(t[start]>validation.FIT_END)&(t[start]<=validation.TUNE_END)),
                      ("late",t[start]>validation.TUNE_END)):
        if mask.sum()!=validation.EXPECTED[wave][0]:
            raise ValueError("Unexpected official cohort")
        pairs = [(p+"conditional_"+m,p+"constant_"+m) for p in ("","half_") for m in ("ce","swap")]
        pairs += [("half_"+m,"half_graph") for m in MODES]+[("half_conditional_swap","half_conditional_ce")]
        if comparator:
            pairs.append(("half_constant_ce","previous"))
        waves[wave] = dict(feeds=int(mask.sum()),ndcg={n:float(v[mask].mean()) for n,v in metrics.items()},
            paired={a+"_minus_"+b:pool.pair(metrics[a][mask],metrics[b][mask],u[start][mask],f[start][mask]) for a,b in pairs})
    path = folder/"val.parquet"
    folds.save_frame(frame.select(pool.KEYS).with_columns(*[pl.Series(n,v) for n,v in scores.items()]),path)
    report = dict(sources=proof,features=names,weights=weights,expert_names=["graph","light","gru","r02"],
                  prior=PRIOR.tolist(),fold_design="one gate and one adapted ranker per held buyer fold",
                  pair_objective="Binary pair logistic with full-NDCG swap discount fixed at the source graph order, scaled 10/M",
                  waves=waves,val_sha=pool.digest(path))
    if comparator:
        report["comparison"] = comparator
    write_json(folder/"report.json",report)
    write_json(Path(__file__).with_name(folder.name+".json"),report)
    print({wave:vals["ndcg"] for wave,vals in waves.items()},flush=True)


def prepare(folder):
    report = json.loads((folder/"report.json").read_text())
    source = folder/"val.parquet"
    if pool.digest(source)!=report["val_sha"] or report["prior"]!=PRIOR.tolist():
        raise ValueError("The validated ensemble or its prior changed")
    weights = [softmax(np.log(PRIOR)+np.asarray(fold["models"]["constant_ce"]["beta"])[0]).tolist()
               for fold in report["weights"]]
    if len(weights)!=5 or [w["held_sha"] for w in report["weights"]]!=report["sources"]["adapter"]["held_folds"]:
        raise ValueError("Incomplete buyer-fold gate")
    identity = dict(sources=report["sources"],experts=report["expert_names"],fold_weights=weights,
                    method="half_constant_ce",folds=[w["held_sha"] for w in report["weights"]])
    model_sha = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    run = folder/"constant_ce"
    run.mkdir(exist_ok=True)
    val = run/"val.parquet"
    folds.save_frame(pl.read_parquet(source,columns=[*pool.KEYS,"half_constant_ce"]).rename({"half_constant_ce":"score"}),val)
    recipe = dict(identity=identity,model_sha=model_sha,val_sha=pool.digest(val),comparison_sha=report["val_sha"])
    write_json(run/"recipe.json",recipe)
    write_json(val.with_suffix(".json"),dict(model_sha256=model_sha,prediction_sha256=recipe["val_sha"],rows=1389971))
    return run,recipe


def forecast(raw, folder, members):
    run,recipe = prepare(folder)
    frame,x,adapted,off,_,_,proof = design("test",raw,members)
    identity = recipe["identity"]
    if proof!=identity["sources"]:
        raise ValueError("Test experts differ from the held-buyer sources")
    branches = [within_feed((x@np.asarray(w)).astype("f4"),off) for w in identity["fold_weights"]]
    score = .5*(adapted+within_feed(np.mean(branches,axis=0),off))
    path = run/"test.parquet"
    tmp = path.with_suffix(".partial")
    write_submission(frame.select(pool.KEYS).with_columns(pl.Series("score",score)),raw/"sample_submission.parquet",tmp)
    tmp.replace(path)
    write_json(path.with_suffix(".json"),dict(model_sha256=recipe["model_sha"],prediction_sha256=pool.digest(path),
                                              matching_val_sha=recipe["val_sha"],rows=len(frame)))
    print(path,pool.digest(path),flush=True)


def chronological(raw, adapter, members, folder, companion=None):
    frame,x,_,off,_,_,proof = design("val",raw,members)
    fit = json.loads((adapter/"validation.json").read_text())
    path = adapter/"held.parquet"
    if pool.digest(path)!=fit["held_sha"] or pool.digest(adapter/"adapted.pt")!=fit["adapted_sha"]:
        raise ValueError("Unexpected chronological adapter forecast")
    start = off[:-1]
    times,users,feeds = [frame[k].to_numpy()[start] for k in ("timestamp","user_id","feed_id")]
    later = times>validation.FIT_END
    test_users = flatten.read_feeds("test")["user_id"].to_numpy()
    banned = np.unique(np.r_[users[later],test_users])
    train = np.flatnonzero(~later&~np.isin(users,banned[banned>0]))
    fingerprint = hashlib.sha256(np.sort(feeds[train]).astype("<i4").tobytes()).hexdigest()
    if fingerprint!=fit["training"]["fit_feed_sha"] or len(train)!=7492:
        raise ValueError("Weights and adapter must see exactly the same earlier buyers")
    y = frame["target"].to_numpy()
    result = minimize(objective,np.zeros(len(PRIOR)),args=(np.ones((len(start),1)),x,y,off,train,np.empty(0),False),
                      jac=True,method="L-BFGS-B",options=dict(maxiter=90,gtol=2e-6,ftol=1e-10))
    if not result.success:
        raise RuntimeError(result.message)
    w = softmax(np.log(PRIOR)+result.x)
    frame = frame.with_columns(pl.Series("learned",(x@w).astype("f4")),pl.Series("fixed_prior",(x@PRIOR).astype("f4")))
    held = frame.filter(pl.col("timestamp")>validation.FIT_END)
    held = pool.join_exact(held,path,"adapted","chronological_adapter")
    f,t,u,y = [held[k].to_numpy() for k in ("feed_id","timestamp","user_id","target")]
    boundary = np.r_[np.flatnonzero(np.r_[True,f[1:]!=f[:-1]]),len(f)]
    starts = boundary[:-1]
    if len(starts)!=6880:
        raise ValueError("Incomplete frozen temporal waves")
    a = within_feed(held["chronological_adapter"].to_numpy(),boundary)
    companion_receipt = None
    if companion is not None:
        extra = json.loads((companion/"validation.json").read_text())
        other_path = companion/"held.parquet"
        if (extra["training"]["fit_feed_sha"]!=fingerprint or pool.digest(other_path)!=extra["held_sha"] or
                pool.digest(companion/"adapted.pt")!=extra["adapted_sha"]):
            raise ValueError("The second temporal adapter must have the same earlier training buyers")
        held = pool.join_exact(held,other_path,"adapted","companion_adapter")
        previous = a
        a = within_feed(.5*(a+within_feed(held["companion_adapter"].to_numpy(),boundary)),boundary)
        companion_receipt = dict(root=str(companion),weights=extra["adapted_sha"],held_sha=extra["held_sha"])
    scores = {key:held[key].to_numpy() for key in ("graph","learned","fixed_prior")}
    for key in tuple(scores):
        scores["half_"+key] = .5*(a+within_feed(scores[key],boundary))
    if companion_receipt:
        scores["single_adapter"] = .5*(previous+within_feed(scores["learned"],boundary))
    per_feed = {k:ndcg(f,y,s) for k,s in scores.items()}
    archive = pl.DataFrame(dict(feed_id=f[starts])).join(pl.read_parquet(validation.ARCHIVE,columns=["feed_id","issued_swa512"]),
                    on="feed_id",validate="1:1",how="left",maintain_order="left")
    if archive["issued_swa512"].null_count():
        raise ValueError("Missing archived held buyer")
    per_feed["issued_swa512"] = archive["issued_swa512"].to_numpy()
    pairs = (("learned","graph"),("learned","fixed_prior"),("half_learned","half_graph"),
             ("half_learned","half_fixed_prior"),("half_learned","issued_swa512"))
    if companion_receipt:
        pairs += (("half_learned","single_adapter"),)
    waves = {}
    for name,mask in (("early",t[starts]<=validation.TUNE_END),("late",t[starts]>validation.TUNE_END),
                      ("both",np.ones(len(starts),bool))):
        waves[name] = dict(feeds=int(mask.sum()),ndcg={k:float(v[mask].mean()) for k,v in per_feed.items()},
            paired={a+"_minus_"+b:pool.pair(per_feed[a][mask],per_feed[b][mask],u[starts][mask],f[starts][mask]) for a,b in pairs})
    report = dict(weights=w.tolist(),train_feeds=len(train),train_sha=fingerprint,
        source_ranks={k:v for k,v in proof.items() if k!="adapter"},temporal_adapter_sha=fit["adapted_sha"],
        temporal_held_sha=fit["held_sha"],input_columns=len(fit["training"]["inputs"]),waves=waves)
    if companion_receipt:
        report["companion"] = companion_receipt
    tag = folder.name.removeprefix("slate-mixture-")
    suffix = "" if companion is None else f"-{companion.parent.name}-{companion.name}"
    write_json(Path(__file__).with_name(f"temporal-mixture-{tag}-{adapter.name}{suffix}.json"),report)
    print({name:d["ndcg"] for name,d in waves.items()},flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",nargs="?",choices=("fit","prepare","test","chronological"),default="fit")
    p.add_argument("--temporal-adapter",type=Path,default=GRAPH/"finetune-512-expanded")
    p.add_argument("--temporal-companion",type=Path,help="Average in a second adapter fitted on the same earlier buyers")
    p.add_argument("--raw",type=Path,default=ROOT/"raw/competition")
    p.add_argument("--run",type=Path)
    p.add_argument("--graph-run",type=Path,default=GRAPH)
    p.add_argument("--graph-step",type=int,default=544)
    p.add_argument("--graph-peer",nargs=2,metavar=("RUN","STEP"),help="Average a second source with the graph before fitting the gate")
    p.add_argument("--light-step",type=int,default=512)
    p.add_argument("--gru-step",type=int,default=256)
    p.add_argument("--adapter",type=Path,default=ADAPTER)
    p.add_argument("--additional-adapter",type=Path,action="append",default=[],
                   help="Give each verified buyer-fold adapter equal weight on the adapted side")
    p.add_argument("--comparison",type=Path,help="Existing mixture for the paired comparison of replaced experts")
    args = p.parse_args()
    if args.temporal_companion is not None and (args.action!="chronological" or
            args.temporal_adapter.resolve()==args.temporal_companion.resolve()):
        p.error("The temporal companion must be a distinct earlier-only adapter")
    members = [("graph",str(args.graph_run),str(args.graph_step)),("light",str(ROOT/"light192-907"),str(args.light_step)),
               ("gru",str(ROOT/"gru128-1531"),str(args.gru_step)),("adapter",str(args.adapter),"adapted")]
    if len({p.resolve() for p in [args.adapter,*args.additional_adapter]})!=1+len(args.additional_adapter):
        p.error("Each fine-tuned source must appear once")
    if args.additional_adapter and (args.run is None or args.action=="chronological"):
        p.error("Use a named buyer-fold experiment for additional adapters")
    members += [(f"adapter_{i}",str(folder),"adapted") for i,folder in enumerate(args.additional_adapter,2)]
    if args.graph_peer:
        root,step=args.graph_peer
        if args.run is None or not step.isdigit() or (Path(root).resolve(),int(step))==(args.graph_run.resolve(),args.graph_step):
            p.error("Supply a distinct training checkpoint and a named output for a paired graph source")
        members.append(("graph_peer",str(Path(root)),step))
    standard = not args.graph_peer and not args.additional_adapter and (args.graph_run,args.graph_step,args.light_step,args.gru_step,args.adapter)==(GRAPH,544,512,256,ADAPTER)
    if args.run is None:
        suffix = "544" if standard else f"{args.graph_run.name}-{args.graph_step}-l{args.light_step}-r{args.gru_step}-{args.adapter.parent.name}-{args.adapter.name}"
        args.run = ROOT/("slate-mixture-"+suffix)
    if (not standard and args.run.resolve()==(ROOT/"slate-mixture-544").resolve()) or (
            args.comparison is not None and args.run.resolve()==args.comparison.resolve()):
        p.error("The new mixture needs a separate output directory")
    args.run.mkdir(parents=True,exist_ok=True)
    if args.action=="chronological":
        chronological(args.raw,args.temporal_adapter,members,args.run,args.temporal_companion)
    elif args.action=="prepare":
        prepare(args.run)
    elif args.action=="test":
        forecast(args.raw,args.run,members)
    else:
        fit(args.raw,args.run,members,args.adapter,args.comparison)

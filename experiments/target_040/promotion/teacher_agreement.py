"""Measure how well available source scores can reproduce the missing historical ensemble."""
import json
from pathlib import Path

import numpy as np
import polars as pl
from avito_ranker.data import flatten

from neural_prepare import write_json
from .. import validation
from ..full_graph import peers, pool
from ..swing.measure import ndcg
from ..swing.replacement import INCUMBENT
from ..warm_adaptation.run import within_feed


ROOT = Path(".cache/target040")
RAW = ROOT / "raw/competition"
HIST = Path("experiments/target_039/large_signal_search")
PARENT = HIST / "slate_kernel_projection/submission-covisits-kernel-conditional-pairs.parquet"
CERT = HIST / "retrieved_history_ranker/weight_average/mean512-test-verified.json"
SOURCES = [(f"graph{n}",str(ROOT/"graph192-601"),str(n)) for n in (256,512,544)]
SOURCES += [("light",str(ROOT/"light192-907"),"512")]
TARGETS = ["old_graph","parent"]
RIDGE = .01


def design(split):
    frame,x,starts,sizes,proof = peers.read(split,SOURCES,RAW)
    r02 = ROOT / "graph-pool" / f"r02-{split}.parquet"
    parity = json.loads((Path(__file__).parents[1]/"full_graph/r02-parity.json").read_text())["cpu_receipts"]
    if pool.digest(r02) != parity[split]["score_sha256"]:
        raise ValueError("Unrecognized r02 source")
    frame = pool.join_exact(frame,r02,"score","r02")
    x = np.column_stack([x,within_feed(frame["r02"].to_numpy(),np.r_[starts,len(frame)])])
    return frame,x,starts,sizes,proof


def normalized(arr, starts, sizes):
    arr = arr.astype("f8")
    arr -= np.repeat(np.add.reduceat(arr,starts)/sizes,sizes)
    sd = np.sqrt(np.add.reduceat(arr*arr,starts)/sizes)
    return arr/np.repeat(np.where(sd>0,sd,1.),sizes)


def coefficients(x, target, sizes, roster):
    # Each slate has one vote. The unit-variance inputs make the ridge scale comparable.
    weights = np.repeat(roster.astype("f8")/sizes,sizes)
    matrix = x.astype("f8").T*weights
    gram = matrix @ x
    gram.flat[::len(gram)+1] += RIDGE*roster.sum()
    return np.linalg.solve(gram,matrix @ target)


def agreements(feeds, items, starts, sizes, a, b, use):
    ranks = []
    order_ref = np.arange(len(feeds))-np.repeat(starts,sizes)
    for scores in (a,b):
        order = np.lexsort((items,-scores,feeds))
        r = np.empty(len(order),"i4")
        r[order] = order_ref
        ranks.append(r)
    d = (ranks[0]-ranks[1]).astype("f8")
    rho = 1-6*np.add.reduceat(d*d,starts)/(sizes.astype("f8")*(sizes.astype("f8")**2-1))
    same = np.logical_or.reduceat((ranks[0]==0)&(ranks[1]==0),starts)
    err = np.add.reduceat((a-b)**2,starts)/sizes
    return dict(feeds=int(use.sum()), mean_spearman=float(rho[use].mean()),
                first_agreement=float(same[use].mean()), per_feed_rmse=float(np.sqrt(err[use].mean())))


def main():
    old = json.loads(CERT.read_text())["files_sha256"]
    if pool.digest(INCUMBENT) != old["submission"] or pool.digest(PARENT) != old["public_kernel"]:
        raise ValueError("Issued ensemble and its parent must match their release fingerprints")
    frame,x,start,n,proof = design("test")
    frame = pool.join_exact(frame,INCUMBENT,"score","issued")
    frame = pool.join_exact(frame,PARENT,"score","parent")
    parent = normalized(frame["parent"].to_numpy(),start,n)
    issued = frame["issued"].to_numpy()
    recovered = 2*issued.astype("f8")-parent
    unit_error = float(np.max(np.abs(1-np.sqrt(np.add.reduceat(recovered**2,start)/n))))
    if unit_error > 1e-4 or not np.array_equal(((parent+recovered)*.5).astype("f4"),issued):
        raise ValueError("Inverted test component does not reproduce the normalized source or issued scores")
    target = np.column_stack([recovered,parent])
    meta = flatten.read_feeds("test").select("feed_id","timestamp","user_id").sort("feed_id")
    f,i = [frame[k].to_numpy() for k in pool.KEYS]
    if not np.array_equal(meta["feed_id"].to_numpy(),f[start]):
        raise ValueError("Test buyer metadata is misaligned")
    day,u = flatten.moscow_day(meta["timestamp"].to_numpy()), meta["user_id"].to_numpy()
    held = day >= np.unique(day)[2]
    fit = ~held & ~np.isin(u,u[held & (u>0)])
    trial = x @ coefficients(x,target,n,fit)
    agreement = {k:agreements(f,i,start,n,a,b,held) for k,a,b in (
        ("old_graph",recovered,trial[:,0]),("parent",parent,trial[:,1]),("issued",issued,trial.mean(axis=1)))}
    coef = coefficients(x,target,n,np.ones(len(n),bool))
    del frame,x,trial,target,recovered,parent
    frame,x,start,n,new_proof = design("val")
    if new_proof != proof:
        raise ValueError("Reproduction uses different source weights on test and validation")
    f,y = [frame[k].to_numpy() for k in ("feed_id","target")]
    trial = x @ coef
    archive = pl.DataFrame(dict(feed_id=f[start])).join(pl.read_parquet(validation.ARCHIVE),
                    on="feed_id",how="left",validate="1:1",maintain_order="left")
    measured = {}
    for name, real, scores in (("old_graph","mean512",trial[:,0]),("parent","public_kernel",trial[:,1]),
                               ("issued","issued_swa512",trial.mean(axis=1))):
        actual = archive[real].to_numpy()
        replica = ndcg(f,y,scores.astype("f4"))
        stages = {"available":np.isfinite(actual),"early":archive["early"].to_numpy(),"late":archive["late"].to_numpy()}
        measured[name] = {}
        for stage,mask in stages.items():
            mask = mask & np.isfinite(actual)
            delta = replica[mask]-actual[mask]
            measured[name][stage] = dict(feeds=int(mask.sum()), measured=float(actual[mask].mean()),
                approximate=float(replica[mask].mean()), difference=float(delta.mean()), per_feed_rmse=float(np.sqrt(np.mean(delta**2))),
                exactly_equal=float(np.mean(abs(delta)<1e-12)), per_feed_correlation=float(np.corrcoef(replica[mask],actual[mask])[0,1]))
    result = dict(sources=proof,r02_sha=pool.digest(ROOT/"graph-pool/r02-test.parquet"), issued_sha=old["submission"],
        parent_sha=old["public_kernel"], max_inverted_graph_rms_error=unit_error, holdout_train_feeds=int(fit.sum()),
        holdout_test_feeds=int(held.sum()), held_days=np.unique(day[held]).tolist(), test_score_agreement=agreement,
        ridge=RIDGE, input_columns=[s[0] for s in SOURCES]+["r02"], targets=TARGETS, coefficients=coef.tolist(),
        validation_agreement=measured, target_origin="Earlier public submission scores on unlabeled test slates. Validation labels used only to evaluate the approximation.")
    write_json(Path(__file__).with_name("teacher-agreement.json"),result)
    print(agreement,measured,flush=True)


if __name__ == "__main__":
    main()

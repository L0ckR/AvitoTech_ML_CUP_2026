"""Check whether averaging ListNet output scores recovers useful confidence information."""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "experiments/neural_fulltrain_20261117"), str(ROOT / "experiments/neural_hypotheses_20261117"), str(ROOT)]
from compare import checked_scores, ordinal, per_feed_ndcg, SEEDS
from joint_analysis import paired_statistics, holm
from evaluate import write_submission

NAMES = ["mean_logit", "mean_probability"]

def combine(frames):
    f = frames[0]
    feeds, items = (f[c].to_numpy() for c in ("feed_id", "item_id"))
    starts = np.r_[0, np.flatnonzero(np.diff(feeds)) + 1]
    size = np.diff(np.r_[starts, len(f)])
    values = np.column_stack([frame["score"].to_numpy() for frame in frames]).astype(np.float64)
    exp = np.exp(values - np.repeat(np.maximum.reduceat(values, starts, axis=0), size, axis=0))
    probabilities = exp / np.repeat(np.add.reduceat(exp, starts, axis=0), size, axis=0)
    return {name:ordinal(feeds, items, a.mean(axis=1)) for name,a in zip(NAMES,(values,probabilities))}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--main", type=Path, default=Path("/tmp/avito-fulltrain/results/train-r02"))
    ap.add_argument("--template", type=Path, default=Path("/tmp/avito-ml-cup-2026/neural-raw/test/sample_submission.parquet"))
    args=ap.parse_args()
    a=checked_scores(args.main/"ensemble-validation.parquet",labels=True)
    per=pl.read_parquet(ROOT/"experiments/neural_fulltrain_20261117/comparison-r02/per_feed.parquet").sort("feed_id")
    group,labels=(a[c].to_numpy() for c in ("feed_id","target"))
    variants=combine([checked_scores(args.main/f"seed-{s}/validation_predictions.parquet",a,labels=True) for s in SEEDS])
    ids,base=per_feed_ndcg(group,labels,a["score"].to_numpy())
    np.testing.assert_array_equal(ids,per["feed_id"])
    np.testing.assert_allclose(base,per["full_three_seed_ensemble"].to_numpy(),rtol=0,atol=1e-12)
    result={}
    for name,arr in variants.items():
        _,v=per_feed_ndcg(group,labels,arr)
        result[name]={}
        for split,mask in [("tune",per["tuning"].to_numpy()),("late",~per["tuning"].to_numpy())]:
            result[name][split]={"ndcg":float(v[mask].mean()),**paired_statistics((v-base)[mask],per["user_cluster"].to_numpy()[mask])}
    passing=[]
    for name,pval in zip(NAMES,holm([max(x[s]["p_signflip_two_sided"] for s in ["tune","late"]) for x in result.values()])):
        result[name]["replication_p_holm"]=float(pval)
        if pval<=.05 and all(result[name][s]["delta_ndcg"]>0 for s in ("tune","late")):passing.append(name)
    selection=max(passing,key=lambda name:result[name]["tune"]["ndcg"]) if passing else None
    if selection:
        t=checked_scores(args.main/"submission-ensemble.parquet")
        prediction=combine([checked_scores(args.main/f"seed-{s}/submission.parquet",t) for s in SEEDS])[selection]
        write_submission(t.select("feed_id","item_id").with_columns(pl.Series("score",prediction)),args.template,ROOT/"solution"/f"submission-r02-{selection}.parquet")
    (HERE/"results.json").write_text(json.dumps({"variants":result,"selected":selection},indent=2)+"\n")
    print(json.dumps(result))
if __name__=="__main__":main()

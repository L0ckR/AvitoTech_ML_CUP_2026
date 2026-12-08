"""Test whether separated bouts add evidence beyond an equal number of old semantic matches."""

import json
from pathlib import Path
import sys
import argparse

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from experiments.target_039.audience_item_response.calibrate import ARCHIVE, KEYS, PREPARED, checked_keys, rank
from experiments.target_039.error_led_signal.audit import FIT_END, TUNE_END
from experiments.target_039.error_led_signal.recurrence import WORK


def estimate(f, mode):
    # 10 candidate-rank percentiles; 0 is the highest. Exact old match count in all analyses.
    variables = ["old_n85", "r02_decile"]
    if mode == "within_feed":
        variables.append("feed_id")
    else:
        variables += ["history_length_bin", "feed_size_bin"]
    keys = f.select(variables).to_numpy()
    _, strata = np.unique(keys, axis=0, return_inverse=True)
    feed = f["feed_id"].to_numpy()
    uid = f["user_id"].to_numpy()
    users = np.unique(np.where(uid > 0, uid, -feed.astype(np.int64)-1), return_inverse=True)[1]
    group = (f["true_episodes85"].to_numpy() >= 2).astype(int)
    y = f["target"].to_numpy().astype(int)
    # Four cells per stratum: a repeated positive, b repeated unmarked, c burst positive, d burst unmarked.
    cell = (1-group)*2 + 1-y
    def counts(w=None):
        return np.bincount(strata*4+cell, weights=w, minlength=4*(strata.max()+1)).reshape(-1,4).T
    a,b,c,d = counts()
    n = a+b+c+d
    mixed = ((a+b)>0) & ((c+d)>0)
    informative = mixed & ((a+c)>0) & ((b+d)>0)
    common = mixed[strata]
    mask = informative[strata]

    def log_or(a,b,c,d):
        n = a+b+c+d
        den = np.maximum(n, 1)
        A = np.sum(a*d/den)
        B = np.sum(b*c/den)
        return np.log(A / B) if min(A,B) > 0 else np.nan

    ratio = log_or(a,b,c,d)
    # Resample user clusters and re-estimate exposure margins and common support of each stratum in every draw.
    rng = np.random.default_rng(882134)
    clusters = users.max()+1
    boot = np.empty(2000)
    for i in range(len(boot)):
        sampled = np.bincount(rng.integers(clusters, size=clusters), minlength=clusters)
        boot[i] = log_or(*counts(sampled[users]))
    finite = boot[np.isfinite(boot)]
    low, high = np.exp(np.quantile(finite,[.025,.975])) if len(finite) else [None,None]
    def group_counts(mask):
        return [{"group": name, "candidates": int((mask & (group == g)).sum()),
                 "positives": int((mask & (group == g) & (y==1)).sum())}
                for name,g in [("one_burst",0),("separated_bouts",1)]]
    # Equal-odds conditional null, fixing the positive and recurrence count in each stratum.
    null_expected = ((a+b)*(a+c)/n)[informative].sum()
    return {"exact_strata_variables": variables, "all_eligible": group_counts(np.ones(len(y),bool)),
            "common_support": group_counts(common), "informative_support": group_counts(mask),
            "total_feeds": int(np.unique(feed).size), "common_support_feeds": int(np.unique(feed[common]).size),
            "informative_feeds": int(np.unique(feed[mask]).size), "informative_strata": int(informative.sum()),
            "multiple_bouts_observed_in_informative_strata": int(a[informative].sum()),
            "multiple_bouts_equal_odds_expected_in_informative_strata": float(null_expected),
            "common_mantel_haenszel_or": float(np.exp(ratio)), "ci95_user_cluster_bootstrap": [low, high],
            "valid_draws": len(finite)}


def main(rows):
    before = checked_keys(pl.read_parquet(ARCHIVE, columns=[*KEYS,"target","score"]))
    before = before.with_columns(pl.Series("rank",rank(before,before["score"])))
    base = checked_keys(pl.scan_parquet(sorted((PREPARED/"val").glob("*.parquet")))
                        .filter(pl.col("timestamp")>FIT_END).select(*KEYS,"timestamp","feed_size","user_id").collect())
    if not base.select(KEYS).equals(before.select(KEYS)):
        raise ValueError("Archived r02 does not cover expected candidates")
    cols = ["raw_old_only","old_n85","history_length","true_episodes85"]
    features = checked_keys(pl.read_parquet(rows, columns=[*KEYS,*cols]))
    complete = base.hstack(before.select("target","rank")).join(features, on=KEYS, how="left", validate="1:1")
    if complete.select(pl.any_horizontal(pl.col(cols).is_null()).any()).item():
        raise ValueError("Missing eligible flags")
    data = complete.filter((pl.col("raw_old_only")>0) & (pl.col("old_n85")>=2))
    if data["history_length"].max()>256 or data["true_episodes85"].min()<1:
        raise ValueError("Unexpected definition of old matches")
    n = data["feed_size"].to_numpy()
    decile = (10*(n - data["rank"].to_numpy()).astype(int)) // n
    data = data.with_columns(pl.Series("r02_decile",decile),
                             pl.Series("history_length_bin",np.digitize(data["history_length"], [65,97,129,193,256])),
                             pl.Series("feed_size_bin",np.digitize(n,[21,51,120,250])))
    waves = {}
    for name, frame in (("early",data.filter(pl.col("timestamp")<=TUNE_END)),("late",data.filter(pl.col("timestamp")>TUNE_END))):
        waves[name] = {}
        for mode in ("across_feeds","within_feed"):
            res = estimate(frame, mode)
            waves[name][mode] = res
            print(name,mode,res["common_mantel_haenszel_or"],res["ci95_user_cluster_bootstrap"],res["informative_support"],flush=True)
    report = {"question": "Separated bouts vs a single burst among old-only candidates with at least two distinct old matches, cosine >=0.85, no match among most recent 32",
              "eligibility": "all original rank positions, history capped at 256; recurrence requires >=8 intermediate event positions between consecutive old matches",
              "exposure_adjustment": "exact old match count and within-feed rank decile in both designs; across-feeds also size and history bins; within-feed fixes history, length and list context exactly",
              "history_length_bin_bounds": [65,97,129,193,256], "feed_size_bin_bounds": [21,51,120,250],
              "interpretation": "mechanism diagnostic of frozen policy; informative strata contain both exposures and outcomes. Comparisons are observational.",
              "waves": waves}
    (HERE/"recurrence_check.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, default=WORK/"rows.parquet")
    main(parser.parse_args().rows)

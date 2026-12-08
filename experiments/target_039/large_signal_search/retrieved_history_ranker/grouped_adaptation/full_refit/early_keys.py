"""Export the fixed nested roster; optionally assemble verified early buyer-held logits."""
import argparse
import json
from types import SimpleNamespace

import numpy as np
import polars as pl

from . import external, ladder, train
from .. import roster, run
from ..dataset import Split
from ..upstream import load
from ... import evaluate as ev, seed_pool
from ...weight_average import collect


def early_keys():
    plan = json.loads((external.HERE / "plan.json").read_text())
    ft, _, _ = load()
    fields, _ = roster.native_metadata(roster.NATIVE)
    feed, user, time, size = fields.T
    # Use the production temporal roster and nested split without loading feature matrices.
    val = Split.__new__(Split)
    val.slates = SimpleNamespace(feed=feed, timestamp=time)
    val.user_ids, val.feed_sizes = user, size
    fit, _ = val.temporal_fit()
    parts, _ = train.partitions(val, ft)
    assigned = np.full(len(fit), -1, np.int8)
    for k, part in enumerate(parts):
        omitted = ~np.isin(fit, part)
        if np.any(assigned[omitted] != -1) or run.ids_sha(feed[part]) != plan["subsets"][f"early80_fold{k}"]["sha"]:
            raise ValueError("Earlier fit roster or nested holdout changed")
        assigned[omitted] = k
    if assigned.min() < 0 or run.ids_sha(feed[fit]) != plan["subsets"]["early100"]["sha"]:
        raise ValueError("The early OOF must cover every early feed exactly once")
    labels = pl.DataFrame(dict(feed_id=feed[fit].astype("i4"), fold=assigned)).sort("feed_id")
    path = external.HERE / "early-folds.parquet"
    if path.exists() and not pl.read_parquet(path).equals(labels):
        raise ValueError("Different registered nested roster")
    if not path.exists():
        run.save_scores(labels, path)
    return labels, plan


def assemble(labels, plan):
    keys, _ = seed_pool.canonical("val")
    results, digests = [], {}
    for fold in range(5):
        take = labels.filter(pl.col("fold") == fold).select("feed_id").cast({"feed_id":keys.schema["feed_id"]})
        group = keys.join(take, on="feed_id", how="semi").sort(ev.KEY)
        cols, digests[fold] = [], {}
        for seed in collect.SEEDS:
            values, digests[fold][seed] = ladder.load_early(fold, seed, "held", group, plan)
            cols.append(pl.Series(f"ft{seed}", values))
        results.append(group.with_columns(*cols, pl.lit(fold,dtype=pl.Int8).alias("fold")))
    merged = pl.concat(results).sort(ev.KEY)
    if len(merged) != 726714 or merged["feed_id"].n_unique() != 7533 or merged.select(ev.KEY).is_duplicated().any():
        raise ValueError("Wrong combined early buyer-held output")
    path = train.WORK / "early-held.parquet"
    run.save_scores(merged, path)
    ev.write_report(path.with_suffix(".json"), dict(sha=ev.sha(path), rows=len(merged), feeds=7533,
                    plan_sha=ev.sha(external.HERE / "plan.json"), sources=digests))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assemble", action="store_true")
    args = cli.parse_args()
    labels, plan = early_keys()
    if args.assemble:
        assemble(labels, plan)
    print(labels.group_by("fold").len().sort("fold"), flush=True)

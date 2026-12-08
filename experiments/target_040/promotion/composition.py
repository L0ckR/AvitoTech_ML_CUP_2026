"""Standardize paired validation NDCG to the observable composition of unlabeled test feeds."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import polars as pl

from neural_prepare import write_json
from .. import validation
from ..full_graph import pool, segments
from ..reference_inputs.exposure import OUT as EXPOSURE
from ..swing.measure import ndcg, offsets


def strata(frame):
    # The exposure split is at 50% of candidates. Group empty and short histories together.
    length, history, seen = (frame[k].to_numpy() for k in ("length", "history", "exposed_share"))
    return (length * 3 + np.maximum(history - 1, 0)) * 2 + (seen >= 2)


def substitution_rules(frame):
    long = frame["length"].to_numpy() >= 1
    supported = frame["exposed_share"].to_numpy() >= 2
    return {"at_least_50":long, "at_least_50_and_most_seen":long & supported}


def public_roster(timestamps):
    """Keep equal timestamps together at the competition's nearest 30% split."""
    times,counts=np.unique(timestamps,return_counts=True)
    cumulative=counts.cumsum()[:-1]
    distance=np.abs(10*cumulative-3*len(timestamps))
    candidates=np.flatnonzero(distance==distance.min())
    if len(candidates)!=1:
        raise ValueError("The nearest chronological boundary is ambiguous")
    cutoff=int(times[candidates[0]])
    public=timestamps<=cutoff
    return public,dict(last_public_timestamp=cutoff,first_private_timestamp=int(timestamps[~public].min()),
                       feeds_at_cutoff=int((timestamps==cutoff).sum()),public_feeds=int(public.sum()),
                       private_feeds=int((~public).sum()),rule="Nearest 30% by count, preserving timestamp ties")


def standardize(new, old, group, cluster, target):
    n = np.bincount(group, minlength=18)
    target_counts = np.bincount(target, minlength=18)
    supported = n > 0
    covered = int(target_counts[supported].sum())
    if covered == 0:
        raise ValueError("No observed test cells in this validation wave")
    cell_share = np.where(supported, target_counts / covered, 0.)
    weight = cell_share[group] / n[group]
    delta = new - old
    cell_mean = np.bincount(group, weights=delta, minlength=18) / np.maximum(n, 1)
    np.testing.assert_allclose((n / len(delta)) @ cell_mean, delta.mean(), atol=1e-13)
    estimate = float(weight @ delta)
    np.testing.assert_allclose([weight.sum(), cell_share @ cell_mean, (weight @ new) - (weight @ old)],
                               [1., estimate, estimate], atol=1e-12)
    # Treat the target mix as observed. Center within cells because their weights are fixed.
    ids, index = np.unique(cluster, return_inverse=True)
    influence = np.bincount(index, weights=weight * (delta - cell_mean[group]), minlength=len(ids))
    se = float(np.sqrt((influence @ influence) * len(ids) / (len(ids) - 1)))
    return dict(feeds=len(delta), clusters=len(ids), target_feeds=len(target), covered_target=covered,
                coverage=covered / len(target), source_cell_counts=n.tolist(), target_cell_counts=target_counts.tolist(),
                effective_feeds=float(1. / (weight @ weight)), maximum_feed_weight=float(weight.max()),
                raw_delta=float(delta.mean()), standardized_candidate=float(weight @ new),
                standardized_incumbent=float(weight @ old), standardized_delta=estimate,
                cluster_ci95=[estimate - 1.96 * se, estimate + 1.96 * se])


def run(args):
    exposure = json.loads((EXPOSURE / "receipt.json").read_text())["sha256"]
    for split in ("val", "test"):
        if pool.digest(EXPOSURE / (split + ".npy")) != exposure[split]:
            raise ValueError("Exposure table changed")
    feeds, test = segments.segments("val"), segments.segments("test")
    test_day = (test["timestamp"].to_numpy() + 3 * 3600) // 86400
    first_date = datetime.fromtimestamp(int(test_day.min()) * 86400, tz=timezone.utc).date().isoformat()
    target = strata(test)
    public,cut=public_roster(test["timestamp"].to_numpy())
    before=test["timestamp"].to_numpy()<cut["last_public_timestamp"]
    targets = {"all_test":target, "first_test_day":target[test_day == test_day.min()],
               "public_test":target[public],"private_test":target[~public],
               "public_without_boundary":target[before],"private_with_boundary":target[~before]}
    if len(target) != 28595:
        raise ValueError("Incomplete unlabeled test roster")
    source_groups = strata(feeds)
    scores = pl.read_parquet(args.scores, columns=[*pool.KEYS, args.column]).rename({args.column:"score"})
    frame = validation.align(validation.read_labels(args.raw), scores)
    f, y, score = [frame[k].to_numpy() for k in ("feed_id", "target", "score")]
    starts, _ = offsets(f)
    feeds = feeds.join(pl.read_parquet(validation.ARCHIVE, columns=["feed_id","issued_swa512"]),
                       on="feed_id", how="left", validate="1:1", maintain_order="left")
    feed_id, users, ts, old = [feeds[k].to_numpy() for k in ("feed_id","user_id","timestamp","issued_swa512")]
    if not np.array_equal(feed_id, f[starts]) or not np.array_equal(ts, frame["timestamp"].to_numpy()[starts]):
        raise ValueError("Feed roster does not match the labelled candidate keys")
    clusters = np.where(users > 0, users.astype("i8"), -1 - feed_id.astype("i8"))
    new = ndcg(f, y, score)
    early = (ts > validation.FIT_END) & (ts <= validation.TUNE_END)
    late = ts > validation.TUNE_END
    if [int(early.sum()), int(late.sum())] != [2069, 4811] or not np.isfinite(old[early | late]).all():
        raise ValueError("Missing archived full-list NDCG on held feeds")
    result = {}
    conditional = {}
    for name, take in (("early", early), ("late", late), ("both", early | late)):
        result[name] = {key:standardize(new[take], old[take], source_groups[take], clusters[take], group)
                        for key, group in targets.items()}
        if args.whole_feeds:
            policies = {}
            for key,replace in substitution_rules(feeds).items():
                scores = np.where(replace[take],new[take],old[take])
                standardized = standardize(scores,old[take],source_groups[take],clusters[take],target)
                policies[key] = dict(switched=int(replace[take].sum()), ndcg=float(scores.mean()),
                                     paired=pool.pair(scores,old[take],users[take],feed_id[take]),
                                     test_mix_delta=standardized["standardized_delta"],
                                     test_mix_ci=standardized["cluster_ci95"])
            conditional[name] = policies
    report = dict(candidate=str(args.scores), column=args.column, prediction_sha=pool.digest(args.scores),
                  archive_sha=pool.digest(validation.ARCHIVE), exposure_sha={s:exposure[s] for s in ("val","test")},
                  target_first_moscow_date=first_date, chronological_test_split=cut, length_bins=[50,120], history_bins=[64,192],
                  exposure_bin="share with earlier train exposure > 0.50", waves=result,
                  uncertainty="Conditional on the observed test covariates. Known buyers are clusters and anonymous feeds are independent.")
    if args.whole_feeds:
        report.update(whole_feed_replacement=conditional, test_switches={k:int(v.sum()) for k,v in substitution_rules(test).items()})
    write_json(args.out, report)
    print({k:{name:row["standardized_delta"] for name,row in v.items()} for k,v in result.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--column", default="score")
    p.add_argument("--raw", type=Path, default=Path(".cache/target040/raw/competition"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--whole-feeds",action="store_true",help="Measure two fixed whole-slate substitutions against the issued file")
    run(p.parse_args())

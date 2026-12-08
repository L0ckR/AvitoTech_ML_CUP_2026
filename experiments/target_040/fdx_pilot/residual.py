"""Test a shallow LambdaMART residual from FDX and frozen trajectory features."""

import argparse
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from avito_ranker.ensemble.feeds import FeedIndex
from scipy.special import ndtri

from neural_prepare import write_json
from .. import validation
from ..fdx16p20.configure import CACHE
from ..swing.measure import ndcg
from ..trajectory import adapter
from .blend import (
    ALIGNMENT, ANCHOR, FLAT, PARENTS, TEMPLATE, load_scores, load_split, midrank, pair,
    serialize_submission, sha256, test_changes, tie_free_ranks, wave_masks,
)


TRAJECTORY = CACHE / "trajectory/causal-65536/encoder192/step-6336"
WEIGHTS = (0, 0.0625, 0.125, 0.25, 0.5, 1.0)
ROUNDS = 40
PARAMS = dict(objective="lambdarank", label_gain=[0, 1], lambdarank_truncation_level=300,
              learning_rate=0.05, max_depth=3, num_leaves=7, min_data_in_leaf=400, lambda_l2=25,
              max_bin=127, deterministic=True, force_col_wise=True, seed=951, verbosity=-1)
NAMES = ["anchor_normal_rank", "fdx_normal_rank", "fdx_minus_anchor", "fdx_raw", *adapter.PRIOR, *adapter.PERSONAL]


def normal_rank(scores, row_feeds, sizes):
    rank = midrank(scores, row_feeds).astype(np.float64)
    return ndtri((rank - 0.5) / sizes[row_feeds]).astype(np.float32)


def features(args, split, receipt, row_feeds, keys, sizes):
    anchor, anchor_sha = load_scores(PARENTS, ANCHOR, split, receipt["rows"],
                                     receipt["models"][ANCHOR]["aligned_sha256"])
    fdx, fdx_sha = load_scores(args.output, "fdx", split, receipt["rows"])
    initial = normal_rank(anchor, row_feeds, sizes)
    fdx_rank = normal_rank(fdx, row_feeds, sizes)
    encoded, model_sha = adapter.read(args.trajectory, split)
    keyed = pl.DataFrame({"feed_id": keys[:, 0], "item_id": keys[:, 1]})
    encoded = keyed.join(encoded, on=validation.KEYS, how="left", validate="1:1", maintain_order="left")
    matrix = np.column_stack((initial, fdx_rank, fdx_rank - initial, fdx, encoded.select(NAMES[4:]).to_numpy())).astype(np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError(f"Incomplete or nonfinite features on {split}")
    proof = dict(anchor_sha256=anchor_sha, fdx_sha256=fdx_sha, trajectory_model_sha256=model_sha,
                 trajectory_predictions_sha256=sha256(args.trajectory / f"{split}.parquet"),
                 keys_sha256=receipt["candidate_keys_sha256"])
    return anchor, initial, matrix, proof


def rosters(table, test_table, held):
    time, users = (table[name].to_numpy() for name in ("timestamp", "user_id"))
    blocked = np.unique(np.r_[users[held], test_table["user_id"].to_numpy()])
    outer_fit = ~held & ~np.isin(users, blocked[blocked > 0])
    if outer_fit.sum() != 7492:
        raise ValueError("The fit roster must match the 7,492 earlier buyer-disjoint feeds")
    cutoff = int(np.sort(time[outer_fit])[2 * outer_fit.sum() // 3 - 1])
    calibration = outer_fit & (time > cutoff)
    calibration_users = np.unique(users[calibration & (users > 0)])
    inner_fit = outer_fit & (time <= cutoff) & ~np.isin(users, calibration_users)
    if not inner_fit.any() or not calibration.any() or time[inner_fit].max() >= time[calibration].min():
        raise ValueError("Inner calibration must follow training chronologically")
    return {"inner_fit": inner_fit, "inner_calibration": calibration, "outer_fit": outer_fit}, cutoff


def fit(matrix, labels, sizes, initial, mask, threads):
    rows = mask.repeat(sizes)
    data = lgb.Dataset(matrix[rows], label=labels[rows], group=sizes[mask], init_score=initial[rows], feature_name=NAMES)
    return lgb.train(dict(PARAMS, num_threads=threads), data, num_boost_round=ROUNDS)


def rerank(weight, residual, initial, anchor, index, row_feeds, item_ids):
    if weight == 0:
        return anchor
    score = initial + weight * residual
    return tie_free_ranks(score, anchor, index, row_feeds, item_ids)


def run(args):
    aligned = json.loads(ALIGNMENT.read_text())
    val_table, val_feeds, val_keys = load_split(FLAT, "val", aligned["val"])
    test_table, test_feeds, test_keys = load_split(FLAT, "test", aligned["test"])
    val_index = FeedIndex.from_table(val_table)
    groups = wave_masks(val_table)
    masks, cutoff = rosters(val_table, test_table, groups["held"])
    anchor, initial, matrix, val_proof = features(args, "val", aligned["val"], val_feeds, val_keys, val_index.sizes)
    labels = np.load(FLAT / "val/cand_target.npy", allow_pickle=False)
    base = ndcg(val_feeds, labels, anchor)
    np.testing.assert_array_equal(ndcg(val_feeds, labels, initial), base)
    for wave, known in aligned["val"]["models"][ANCHOR]["ndcg"].items():
        np.testing.assert_allclose(base[groups[wave]].mean(), known, atol=1e-12, rtol=0)
    print("Inner fit", int(masks["inner_fit"].sum()), "calibration", int(masks["inner_calibration"].sum()), flush=True)
    inner = fit(matrix, labels, val_index.sizes, initial, masks["inner_fit"], args.threads)
    calibration = masks["inner_calibration"]
    cal_rows = calibration.repeat(val_index.sizes)
    cal_sizes = val_index.sizes[calibration]
    cal_index = FeedIndex(val_table.filter(pl.Series(calibration)), cal_sizes, np.cumsum(cal_sizes) - cal_sizes)
    cal_feeds = cal_index.feed_of_row
    cal_delta = inner.predict(matrix[cal_rows], raw_score=True, num_threads=args.threads).astype(np.float32)
    grid = {}
    for weight in WEIGHTS:
        scores = rerank(weight, cal_delta, initial[cal_rows], anchor[cal_rows], cal_index, cal_feeds, val_keys[cal_rows, 1])
        grid[weight] = float(ndcg(cal_feeds, labels[cal_rows], scores).mean())
    weight = max(grid, key=lambda w: (round(grid[w], 12), -w))
    print("Frozen shrinkage", weight, "inner NDCG", grid, flush=True)

    final = fit(matrix, labels, val_index.sizes, initial, masks["outer_fit"], args.threads)
    residual = final.predict(matrix, raw_score=True, num_threads=args.threads).astype(np.float32)
    scores = rerank(weight, residual, initial, anchor, val_index, val_feeds, val_keys[:, 1])
    diagnostic = rerank(0.25, residual, initial, anchor, val_index, val_feeds, val_keys[:, 1])
    per_feed = ndcg(val_feeds, labels, scores)
    diagnostic_per_feed = ndcg(val_feeds, labels, diagnostic)
    ids, users = (val_table[name].to_numpy() for name in ("feed_id", "user_id"))
    waves = {}
    for wave in ("early", "late", "held"):
        mask = groups[wave]
        waves[wave] = dict(feeds=int(mask.sum()), parent_ndcg=float(base[mask].mean()),
                           selected_ndcg=float(per_feed[mask].mean()),
                           paired=pair(per_feed[mask], base[mask], users[mask], ids[mask]),
                           diagnostic_quarter_ndcg=float(diagnostic_per_feed[mask].mean()),
                           diagnostic_quarter_paired=pair(diagnostic_per_feed[mask], base[mask], users[mask], ids[mask]))
    submission, test_proof = None, None
    if weight > 0:
        test_index = FeedIndex.from_table(test_table)
        test_anchor, test_initial, test_matrix, test_proof = features(args, "test", aligned["test"], test_feeds, test_keys, test_index.sizes)
        test_delta = final.predict(test_matrix, raw_score=True, num_threads=args.threads).astype(np.float32)
        test_scores = rerank(weight, test_delta, test_initial, test_anchor, test_index, test_feeds, test_keys[:, 1])
        submission = serialize_submission(args.output / "submission-residual.parquet", test_scores, test_keys, TEMPLATE)
        submission["changes_vs_lambdamart"] = test_changes(test_scores, test_anchor, test_feeds, test_index.sizes, test_keys[:, 1])
    roster = {name: dict(feeds=int(mask.sum()), rows=int(val_index.sizes[mask].sum()),
                         feed_sha256=hashlib.sha256(np.sort(ids[mask]).astype("<i4", copy=False)).hexdigest())
              for name, mask in masks.items()}
    result = dict(trajectory=str(args.trajectory), validation_sources=val_proof, test_sources=test_proof,
                  fit=roster, inner_cutoff=cutoff, outer_cutoff=validation.FIT_END,
                  baseline_scope="LambdaMART validation forecasts are buyer-OOF over all validation dates; only the residual has a temporal fit. The outer waves have been reused in earlier project experiments.",
                  initial_score="inverse normal quantile of within-feed midrank on val and test, retaining raw LambdaMART at zero weight",
                  calibration_ndcg=grid, selected_weight=weight, features=NAMES, model=PARAMS, iterations=ROUNDS,
                  threads=args.threads, lightgbm_version=lgb.__version__, waves=waves, submission=submission)
    write_json(args.output / "residual-report.json", result)
    print(json.dumps({"selected_weight": weight, "waves": waves, "submission": submission}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Pilot directory containing FDX val and test forecasts")
    parser.add_argument("--trajectory", type=Path, default=TRAJECTORY)
    parser.add_argument("--threads", type=int, default=4)
    run(parser.parse_args())

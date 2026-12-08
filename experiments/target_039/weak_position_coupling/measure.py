"""Compare transfer from production slates with weak and strong position coupling."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from experiments.target_039.new_signal.positive_regimes import design, load_frame
from experiments.target_039.production_policy_distillation.measure import COMMON, FEATURES
from experiments.target_039.retrieval.measure import FIT_END, R02, TUNE_END, VAL, ordinal, per_feed_ndcg
from experiments.neural_fulltrain_20261117.compare import paired_bootstrap, verify_official_labels
from experiments.target_039.strong_supervision.measure import objective
from experiments.target_039.weak_position_coupling.selection import (
    ARMS, KEYS, STRONG_MIN, WEAK_MAX, WIDTH_MIN, group_arrays, production_summaries, select_feeds,
)

PREPARED = Path("/tmp/avito-ml-cup-2026/prep-r01-output/features")
SID = Path("solution/sid-next-item-20261118/per_feed.parquet")
ANCHOR = Path("solution/history-neural-fulltrain-r02/seed-666/run.json")


def fit_teacher(frame, offsets):
    _, _, starts, sizes, groups = group_arrays(frame)
    labels = frame["target"].to_numpy()
    mass = np.add.reduceat(labels, starts)[groups]
    choice = labels / mass
    base = offsets["position_bias"][np.searchsorted(offsets["position_upper_bounds"], frame["pos"].to_numpy())]
    matrix = frame.select(FEATURES).to_numpy(order="c")
    dataset = lgb.Dataset(matrix, label=np.zeros(len(frame), dtype=np.float32), categorical_feature=[0])
    params = dict(COMMON, objective=objective(base, choice, starts, sizes), num_leaves=31, min_data_in_leaf=256,
                  learning_rate=0.07, lambda_l2=6., max_bin=63)
    return lgb.train(params, dataset, num_boost_round=128)


def compare(selected, held, production, randomized, layout, anchor_mode):
    p_off = json.loads(ANCHOR.read_text())["pretraining"]
    p_off["position_bias"] = np.asarray(p_off["position_bias"])
    p_check = production.filter(pl.col("feed_id").is_in(held["feed_id"].implode()))
    p_columns = p_check.select(FEATURES).to_numpy(order="c")
    r_feats = randomized.select(FEATURES).to_numpy(order="c")
    r_feed, r_item = layout["keys"]
    r_width = layout["groups"]
    r_groups = layout["row_group"]
    r_users, r_times = layout["users"], layout["times"]
    test = r_times > FIT_END
    held_users = r_users[test & (r_users > 0)]
    fit = ~test & ((r_users <= 0) | ~np.isin(r_users, held_users))
    kept = test[r_groups]
    training = fit[r_groups]
    f, i, y = r_feed[kept], r_item[kept], layout["candidate_labels"][kept]
    reference = pl.read_parquet(R02 / "ensemble-validation.parquet").sort(*KEYS)
    verify_official_labels(reference, VAL)
    expected = randomized.filter(kept).select(*KEYS, "target").cast(reference.select(*KEYS, "target").schema)
    if not expected.equals(reference.select(*KEYS, "target")) or len(f) != 662210:
        raise ValueError("Held keys and labels differ from official r02")
    old = layout["exact_r02"][kept]
    np.testing.assert_array_equal(old, reference["score"].to_numpy())
    r_ids = layout["feed_ids"][test]
    sid = pl.read_parquet(SID).sort("feed_id")
    np.testing.assert_array_equal(r_ids, sid["feed_id"].to_numpy())
    r02 = per_feed_ndcg(f, y, old)[1]
    np.testing.assert_allclose(r02, sid["r02"].to_numpy(), atol=1e-12, rtol=0.)
    widths = r_width[test]
    medium = (widths >= 51) & (widths <= 119)
    max_rank = np.repeat(widths, widths)
    offsets = np.r_[0, widths.cumsum()[:-1]]
    incumbent = np.where(medium, sid["deployment_behavioral"].to_numpy(), r02)
    scores = {"r02": r02, "incumbent": incumbent}
    top1_changes = {}
    held_p = {}
    features = np.column_stack((layout["matrix"], r_feats)).astype(np.float32)
    target = layout["candidate_labels"][training]
    sizes = r_width[fit]
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    normalized = target / np.repeat(np.add.reduceat(target, starts), sizes)
    anchor = layout["anchor"] if anchor_mode == "logit" else 4. * (layout["exact_r02"] - 0.5) / r_width[r_groups]
    params = dict(COMMON, objective=objective(anchor[training], normalized, starts, sizes),
                  num_leaves=15, min_data_in_leaf=256, lambda_l2=6., learning_rate=0.035, max_bin=63)
    for arm in (*ARMS, "base"):
        if arm != "base":
            p_frame = production.filter(pl.col("feed_id").is_in(pl.Series(selected[arm]).implode()))
            model = fit_teacher(p_frame, p_off)
            prior = model.predict(r_feats, num_threads=COMMON["num_threads"])
            prior_rank = ordinal(r_feed, r_item, prior)
            scores[f"raw_{arm}"] = per_feed_ndcg(f, y, prior_rank[kept])[1]
            p_scores = model.predict(p_columns, num_threads=COMMON["num_threads"])
            p_feed, p_ids, _, _, _ = group_arrays(p_check)
            truth = p_check["target"].to_numpy()
            p_rank = ordinal(p_feed, p_check["item_id"].to_numpy(), p_scores)
            p_metric = per_feed_ndcg(p_feed, truth, p_rank)[1]
            aligned_p = held.sort("feed_id")
            np.testing.assert_array_equal(p_ids, aligned_p["feed_id"].to_numpy())
            held_p[arm] = {"all": float(p_metric.mean()),
                           "weak": float(p_metric[(aligned_p["observed"] <= WEAK_MAX).to_numpy()].mean()),
                           "strong": float(p_metric[(aligned_p["observed"] >= STRONG_MIN).to_numpy()].mean())}
            x = np.column_stack((features, prior, (prior_rank - 0.5) / r_width[r_groups])).astype(np.float32)
        else:
            x = features
        d = lgb.Dataset(x[training], np.zeros(int(training.sum()), dtype=np.float32))
        head = lgb.train(params, d, num_boost_round=64)
        rank = ordinal(f, i, anchor[kept] + head.predict(x[kept], num_threads=COMMON["num_threads"]))
        scores[arm] = per_feed_ndcg(f, y, rank)[1]
        blended_rank = ordinal(f, i, 3 * old + rank)
        blend = per_feed_ndcg(f, y, blended_rank)[1]
        scores[f"sid_{arm}"] = np.where(medium, incumbent, blend)
        top1_changes[arm] = np.add.reduceat((rank == max_rank) & (old != max_rank), offsets) > 0
        top1_changes[f"sid_{arm}"] = (~medium & (np.add.reduceat((blended_rank == max_rank)
                                                                 & (old != max_rank), offsets) > 0))
        print(arm, {k: float(v.mean()) for k, v in scores.items() if k.endswith(arm)}, flush=True)
    contrasts = (("raw_weak", "raw_strong"), ("raw_weak", "raw_mixed"), ("weak", "strong"),
                 ("weak", "mixed"), ("weak", "base"), ("weak", "r02"),
                 ("sid_weak", "sid_strong"), ("sid_weak", "sid_mixed"), ("sid_weak", "incumbent"))
    early = r_times[test] <= TUNE_END
    users = np.where(r_users[test] > 0, r_users[test], -1 - r_ids.astype(np.int64))
    oracle_controls = np.maximum.reduce([incumbent, scores["sid_strong"], scores["sid_mixed"], scores["sid_base"]])
    oracle_blend = np.maximum(oracle_controls, scores["sid_weak"])
    oracle_direct = np.maximum.reduce([incumbent, *(scores[arm] for arm in (*ARMS, "base"))])
    waves = {}
    for name, mask in (("early", early), ("late", ~early)):
        waves[name] = {"feeds": int(mask.sum()), "ndcg": {k: float(v[mask].mean()) for k, v in scores.items()},
                       "top1_changed": {k: int(v[mask].sum()) for k, v in top1_changes.items()},
                       "paired": {f"{a}_vs_{b}": paired_bootstrap((scores[a] - scores[b])[mask], users[mask])
                                  for a, b in contrasts},
                       "oracle_gain": {"blend_over_incumbent": float((oracle_blend - incumbent)[mask].mean()),
                                       "weak_blend_over_other_blends": float((oracle_blend - oracle_controls)[mask].mean()),
                                       "direct_over_incumbent": float((oracle_direct - incumbent)[mask].mean())}}
    return {"fit_feeds": int(fit.sum()), "held_production_ndcg": held_p, "validation": waves}


def run(anchor_mode):
    paths = sorted((PREPARED / "train").glob("*.parquet"))
    if len(paths) != 64:
        raise ValueError("The fixed sample contains 64 prepared production shards")
    summary = production_summaries(paths)
    raw = pl.scan_parquet(sorted((VAL / "impressions").glob("*.parquet")))
    excluded = raw.filter(pl.col("user_id") > 0).select(pl.col("user_id").unique()).collect()["user_id"].implode()
    if summary["timestamp"].max() >= raw.select(pl.col("timestamp").min()).collect().item():
        raise ValueError("Production timestamps must precede randomized labels")
    selected, held, sample = select_feeds(summary, excluded)
    print(json.dumps(sample), flush=True)
    ids = np.unique(np.concatenate((selected["weak"], selected["strong"], held["feed_id"].to_numpy())))
    columns = [*KEYS, "target", "pos", *FEATURES]
    production = (pl.scan_parquet(paths).filter(pl.col("feed_id").is_in(pl.Series(ids).implode()))
                  .select(columns).sort(*KEYS).collect())
    frame, archived = load_frame()
    d = design(frame, archived)
    randomized = pl.read_parquet(sorted((PREPARED / "val").glob("*.parquet")), columns=[*KEYS, "target", *FEATURES]).sort(*KEYS)
    if not randomized.select(*KEYS, "target").equals(frame.select(*KEYS, "target")):
        raise ValueError("Mismatch in randomized candidate views")
    return {"production_shards": [p.name for p in paths], "usable_width_min": WIDTH_MIN, "anchor": anchor_mode,
            "weak_max": WEAK_MAX, "strong_min": STRONG_MIN, "samples": sample,
            **compare(selected, held, production, randomized, d, anchor_mode)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--anchor", choices=("logit", "linear"), default="logit")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.anchor), indent=2, allow_nan=False) + "\n")

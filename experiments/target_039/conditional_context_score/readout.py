"""Test whether the pretrained ranker's conditional context scores correct r02 errors."""

import argparse
import json
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.target_039.new_signal.positive_regimes import (
    FIT_END, KEYS, R02, TUNE_END, design, load_frame, ordinal,
    paired_bootstrap, per_feed_ndcg, score_frame,
)
from experiments.target_039.randomized_refit.replay import SID, sha
from experiments.target_039.strong_supervision.measure import objective

SEED = 20261119


def contextual_features(frame, table, data):
    f, i = data["keys"]
    places = data["exact_r02"]
    score = table["factual"].to_numpy()
    donors = table.select("donor_1", "donor_2", "donor_3").to_numpy(order="c")
    ranks = ordinal(f, i, score)
    category = frame["category_id"].to_numpy()
    rng = np.random.default_rng(SEED)
    factual = np.zeros((len(f), 2), dtype=np.float32)
    extra = np.zeros_like(factual)
    shuffled = np.arange(len(f), dtype=np.int32)
    for a, size in zip(data["starts"], data["groups"]):
        rows = slice(a, a + size)
        current = score[rows].astype(np.float64)
        difference = current[:, None] - donors[rows].astype(np.float64)
        difference -= difference.mean(axis=0)
        current -= current.mean()
        q10, q90 = np.quantile(current, (0.1, 0.9))
        width = max(q90 - q10, .1)
        factual[rows] = np.column_stack((current / width, (ranks[rows] - .5) / size))
        extra[rows] = np.column_stack((difference.mean(axis=1) / width, difference.std(axis=1) / width))
        # A placebo changes item assignment while preserving the feed, category,
        # magnitude distribution, and the r02 rank bucket (at least four slots).
        bins = (places[rows] - 1) // max(4, (size + 9) // 10)
        keys = category[rows].astype(np.int32) * 100 + bins
        for key in np.unique(keys):
            members = np.flatnonzero(keys == key) + a
            if len(members) >= 2:
                order = rng.permutation(members)
                shuffled[order] = np.roll(order, 1)
    np.testing.assert_array_equal(f[shuffled], f)
    np.testing.assert_array_equal(category[shuffled], category)
    return factual, extra, shuffled


def category_slots(preference, order, category, starts, groups):
    result = order.copy()
    for a, size in zip(starts, groups):
        rows = slice(a, a + size)
        for c in np.unique(category[rows]):
            local = np.flatnonzero(category[rows] == c) + a
            preferences = local[np.argsort(-preference[local], kind="stable")]
            result[preferences] = np.sort(order[local])[::-1]
    if not np.array_equal(np.sort(result), np.sort(order)):
        raise ValueError("Category reordering must preserve all original slots")
    return result


def audit_factual(score, frame):
    reference = Path("/tmp/avito-observation-neural-039/validation.parquet")
    table = pl.read_parquet(reference).sort(KEYS)
    if not table.select(KEYS).equals(frame.select(KEYS)):
        raise ValueError("Full factual score reference must align by exact validation candidate keys")
    report = {
        "original_cpu_logit_max_abs_error": float(np.max(np.abs(table["raw"].to_numpy() - score))),
    }
    if report["original_cpu_logit_max_abs_error"] > .02:
        raise ValueError(f"Factual replay materially differs from previously extracted logits: {report}")
    return report


def run(path):
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["views_sha256"] != sha(path / "views.parquet"):
        raise ValueError("Responses must use the exact audited context predictions")
    table = pl.read_parquet(path / "views.parquet")
    frame, r02_scores = load_frame()
    if not frame.select(*KEYS, "target").with_columns(pl.col("target").cast(pl.Int8)).equals(
        table.select(*KEYS, "target")
    ):
        raise ValueError("Validation views have mismatching keys or labels")
    report = audit_factual(table["factual"].to_numpy(), frame)
    data = design(frame, r02_scores)
    factual, extra, shuffled = contextual_features(frame, table, data)
    active = table["active"].to_numpy()
    extra[~active] = 0
    f, i = data["keys"]
    y = data["candidate_labels"]
    old = data["times"] <= FIT_END
    users = data["users"]
    eval_users = users[(~old) & (users > 0)]
    selected_fit = old & ~np.isin(users, eval_users)
    fit = selected_fit[data["row_group"]]
    held = (~old)[data["row_group"]]
    sizes = data["groups"][selected_fit]
    fit_starts = np.r_[0, np.cumsum(sizes)[:-1]]
    held_sizes = data["groups"][~old]
    held_starts = np.r_[0, np.cumsum(held_sizes)[:-1]]
    labels = y[fit] / np.repeat(np.add.reduceat(y[fit], fit_starts), sizes)
    anchor = data["anchor"]
    reference = score_frame(R02 / "ensemble-validation.parquet", frame.filter(held)).to_numpy()
    np.testing.assert_array_equal(reference, data["exact_r02"][held])
    cache = (
        pl.read_parquet(SID).with_columns(pl.col("feed_id").cast(frame["feed_id"].dtype))
        .sort("feed_id")
    )
    if not np.array_equal(cache["feed_id"].to_numpy(), data["feed_ids"][~old]):
        raise ValueError("SID baseline is misaligned with the full evaluation")
    category = frame["category_id"].to_numpy()[held]
    hf, hi = f[held], i[held]
    reference_ndcg = per_feed_ndcg(hf, y[held], reference)[1]
    np.testing.assert_allclose(reference_ndcg, cache["r02"], atol=1e-12, rtol=0)
    sid_gate = (held_sizes >= 51) & (held_sizes <= 119)
    incumbent_ndcg = np.where(sid_gate, cache["deployment_behavioral"].to_numpy(), reference_ndcg)
    common = np.column_stack((data["matrix"], factual, active)).astype(np.float32)
    params = dict(
        num_threads=4, deterministic=True, force_col_wise=True, seed=SEED, verbosity=-1, metric="None",
        num_leaves=15, min_data_in_leaf=256, learning_rate=.035, lambda_l2=6.0, max_bin=63,
        objective=objective(anchor[fit], labels, fit_starts, sizes),
    )
    scores = {
        "simple_context_boost": anchor[held] + .15 * extra[held, 0],
        "simple_context_dampen": anchor[held] - .15 * extra[held, 0],
        "raw_factual": factual[held, 0],
        "raw_context_boost": factual[held, 0] + .5 * extra[held, 0],
        "raw_context_dampen": factual[held, 0] - .5 * extra[held, 0],
    }
    for name, features in (
        ("factual", common),
        ("true_context", np.column_stack((common, extra))),
        ("shuffled_context", np.column_stack((common, extra[shuffled]))),
    ):
        model = lgb.train(params, lgb.Dataset(features[fit], label=np.zeros(fit.sum())), num_boost_round=64)
        scores[name] = anchor[held] + model.predict(features[held], num_threads=4)
        print(f"Trained {name}", flush=True)
    measures = {"r02": reference_ndcg, "sid": incumbent_ndcg}
    for name, value in scores.items():
        ranks = ordinal(hf, hi, value)
        locked = category_slots(value, reference, category, held_starts, held_sizes)
        measures[f"{name}_full"] = per_feed_ndcg(hf, y[held], ranks)[1]
        within = per_feed_ndcg(hf, y[held], locked)[1]
        measures[f"{name}_category_sid"] = np.where(sid_gate, incumbent_ndcg, within)
    comps = {
        "category_sid_true_vs_factual": ("factual_category_sid", "true_context_category_sid"),
        "category_sid_true_vs_shuffled": ("shuffled_context_category_sid", "true_context_category_sid"),
        "category_sid_true_vs_incumbent": ("sid", "true_context_category_sid"),
        "full_true_vs_factual": ("factual_full", "true_context_full"),
        "full_true_vs_shuffled": ("shuffled_context_full", "true_context_full"),
        "full_true_vs_r02": ("r02", "true_context_full"),
        "fixed_boost_category_vs_sid": ("sid", "simple_context_boost_category_sid"),
        "fixed_dampen_category_vs_sid": ("sid", "simple_context_dampen_category_sid"),
        "raw_boost_category_vs_factual": ("raw_factual_category_sid", "raw_context_boost_category_sid"),
        "raw_dampen_category_vs_factual": ("raw_factual_category_sid", "raw_context_dampen_category_sid"),
        "raw_boost_category_vs_sid": ("sid", "raw_context_boost_category_sid"),
        "raw_dampen_category_vs_sid": ("sid", "raw_context_dampen_category_sid"),
    }
    late = data["times"][~old] > TUNE_END
    delta = {
        wave: {k: paired_bootstrap((measures[b] - measures[a])[mask], users[~old][mask])
               for k, (a, b) in comps.items()}
        for wave, mask in (("early", ~late), ("late", late))
    }
    ndcg = {wave: {k: float(v[mask].mean()) for k, v in measures.items()}
            for wave, mask in (("early", ~late), ("late", late))}
    return {
        **manifest, **report, "fit_feeds": int(selected_fit.sum()), "held_feeds": [int((~late).sum()), int(late.sum())],
        "placebo_moved_candidate_fraction": float(np.mean(shuffled != np.arange(len(table)))),
        "candidate_fraction_with_donors": float(active.mean()),
        "pos_fraction_with_donors": float(active[y == 1].mean()),
        "context_shift_abs_p50_p90_p99": np.quantile(np.abs(extra[active, 0]), (.5, .9, .99)).tolist(),
        "ndcg": ndcg, "comparisons": delta,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("views", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.views)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

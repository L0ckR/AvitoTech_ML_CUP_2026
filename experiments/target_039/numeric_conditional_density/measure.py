"""Cross-fitted conditional f1--f5 density residuals on randomized slates."""

import argparse
import json
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.target_039.new_signal.positive_regimes import (
    FIT_END, KEYS, R02, TUNE_END, design, load_frame, ordinal, per_feed_ndcg, score_frame,
)
from experiments.target_039.retrieval.measure import VAL, paired_statistics
from experiments.target_039.strong_supervision.measure import objective

COLS = [f"f{i}" for i in range(1, 6)]
LEVELS = 32
PEERS = 6
CONTEXTS = PEERS ** (len(COLS) - 1)
SEED = 99149
ROUNDS = 64


def raw_matrix(frame):
    cols = ["item_id", "target", *COLS]
    val = (pl.scan_parquet(sorted((VAL / "impressions").glob("*.parquet")))
           .select("feed_id", *cols).explode(cols).sort(KEYS).collect())
    if not val.select(*KEYS, "target").equals(frame.select(*KEYS, "target")):
        raise ValueError("Raw and derived candidate data disagree")
    return val.select(COLS).to_numpy()


def marginal_ranks(values, fit):
    ranks = np.empty_like(values)
    for k in range(values.shape[1]):
        v, weight = np.unique(values[fit, k], return_counts=True)
        grid = (np.cumsum(weight) - 0.5 * weight) / weight.sum()
        ranks[:, k] = np.interp(values[:, k], v, grid)
    return ranks


def matched_peers(category, wave, target_bin, size, feed, rng):
    strata = ((64 * wave + category) * 8 + target_bin // 4) * 5
    strata += np.digitize(size, [20, 51, 120, 200])
    ordered = np.lexsort((rng.random(len(feed)), feed, strata))
    cuts = np.r_[0, 1 + np.flatnonzero(np.diff(strata[ordered])), len(ordered)]
    donor = np.arange(len(feed), dtype=np.int32)
    for a, b in zip(cuts[:-1], cuts[1:], strict=True):
        rows = ordered[a:b]
        frequencies = np.diff(np.r_[0, 1 + np.flatnonzero(np.diff(feed[rows])), len(rows)])
        shift = frequencies.max()
        if 2 * shift <= len(rows):
            donor[rows] = np.roll(rows, shift)
    supported = feed != feed[donor]
    if not np.array_equal(strata, strata[donor]):
        raise ValueError("Peer shuffle escaped its stratum")
    return donor, supported


def model(known_category, known_peer, known_target):
    flat = (known_category.astype(np.int64) * CONTEXTS + known_peer) * LEVELS + known_target
    counts = np.bincount(flat, minlength=64 * CONTEXTS * LEVELS).reshape(64, CONTEXTS, LEVELS)
    by_category = counts.sum(1).astype(np.float64) + 0.5
    by_category /= by_category.sum(1, keepdims=True)
    by_peer = counts.sum(0).astype(np.float64) + 0.5
    by_peer /= by_peer.sum(1, keepdims=True)
    return counts, counts.cumsum(2), by_category, by_category.cumsum(1), by_peer, by_peer.cumsum(1)


def estimate(cells, cats, peer, ybin):
    count, cumulative, by_category, category_cumulative, by_peer, peer_cumulative = cells
    at_bin = count[cats, peer, ybin]
    before = cumulative[cats, peer, ybin] - 0.5 * at_bin
    p_cat = by_category[cats, ybin]
    p_peer = by_peer[peer, ybin]
    pr_cat = category_cumulative[cats, ybin] - 0.5 * p_cat
    pr_peer = peer_cumulative[peer, ybin] - 0.5 * p_peer
    n = cumulative[cats, peer, -1] + 112.0
    density = (at_bin + 64 * p_cat + 48 * p_peer) / n
    rank = (before + 64 * pr_cat + 48 * pr_peer) / n
    gain = np.log(density / p_cat)
    return pr_cat, rank - pr_cat, gain


def conditional_features(raw_rank, frame, fit, data):
    group = data["row_group"]
    times = data["times"][group]
    cats = frame["category_id"].to_numpy().astype(np.int32)
    if cats.min() < 0 or cats.max() >= 64:
        raise ValueError("Published category code outside expected bounds")
    sizes = data["groups"][group]
    feed = data["keys"][0]
    users = data["users"][group]
    fold = ((users.astype(np.uint64) * 2654435761) % 3).astype(np.int8)
    wave = (((times > FIT_END).astype(np.int32)) + (times > TUNE_END))
    actual = np.minimum((raw_rank * LEVELS).astype(np.int32), LEVELS - 1)
    peers = np.minimum((raw_rank * PEERS).astype(np.int32), PEERS - 1)
    marginal = np.zeros_like(raw_rank)
    true = np.zeros((len(frame), 2 * len(COLS)), np.float32)
    placebo = np.zeros_like(true)
    matches = np.zeros(raw_rank.shape, bool)
    rng = np.random.default_rng(SEED)
    diagnostics = {}
    for k, name in enumerate(COLS):
        other = np.delete(peers, k, axis=1)
        context = other @ (PEERS ** np.arange(len(COLS) - 1, dtype=np.int32))
        own_bin = actual[:, k]
        donor, active = matched_peers(cats, wave, own_bin, sizes, feed, rng)
        matches[:, k] = active
        for bucket in range(4):
            known = fit & (fold != bucket)
            take = fit & (fold == bucket) if bucket < 3 else ~fit
            trained = model(cats[known], context[known], own_bin[known])
            ids = np.flatnonzero(take)
            cdf, delta, gain = estimate(trained, cats[ids], context[ids], own_bin[ids])
            marginal[ids, k] = cdf
            _, pd, pg = estimate(trained, cats[ids], context[donor[ids]], own_bin[ids])
            true[ids, k * 2:k * 2 + 2] = np.column_stack((delta, gain))
            placebo[ids, k * 2:k * 2 + 2] = np.column_stack((pd, pg))
        good = np.repeat(active[:, None], 2, axis=1)
        true[:, k * 2:k * 2 + 2] *= good
        placebo[:, k * 2:k * 2 + 2] *= good
        diagnostics[name] = {}
        for a, label in ((1, "early"), (2, "late")):
            take = (wave == a) & active
            at = k * 2 + 1
            diagnostics[name][label] = {
                "coverage": float(take.sum() / (wave == a).sum()),
                "conditional_logdensity_gain": float(true[take, at].mean()),
                "placebo_logdensity_gain": float(placebo[take, at].mean()),
                "changed_peer_tuple": float(np.mean(context[take] != context[donor[take]])),
            }
    return marginal, true, placebo, matches, diagnostics


def rankers(frame, data, absolute, global_ranks, marginal, true, placebo, matches):
    fit_slates = data["times"] <= FIT_END
    fit = fit_slates[data["row_group"]]
    n0 = data["groups"][fit_slates]
    starts = np.r_[0, n0.cumsum()[:-1]]
    y = data["candidate_labels"]
    target = y[fit] / np.repeat(np.add.reduceat(y[fit], starts), n0)
    anchor = data["anchor"]
    feed, item = (k[~fit] for k in data["keys"])
    reference = score_frame(R02 / "ensemble-validation.parquet", frame.filter(~fit)).to_numpy()
    np.testing.assert_array_equal(reference, data["exact_r02"][~fit])
    baseline = per_feed_ndcg(feed, y[~fit], reference)[1]
    common = np.column_stack((data["matrix"], absolute, global_ranks, marginal, matches)).astype(np.float32)
    params = {
        "objective": objective(anchor[fit], target, starts, n0),
        "num_leaves": 15, "min_data_in_leaf": 256, "learning_rate": .035,
        "lambda_l2": 6, "max_bin": 63, "metric": "None", "num_threads": 4,
        "seed": SEED, "deterministic": True, "force_col_wise": True, "verbosity": -1,
    }
    results = {"r02": baseline}
    for arm, x in (
        ("marginal", common),
        ("conditional", np.column_stack((common, true))),
        ("placebo", np.column_stack((common, placebo))),
    ):
        ds = lgb.Dataset(x[fit], np.zeros(fit.sum(), np.float32))
        fit_model = lgb.train(params, ds, num_boost_round=ROUNDS)
        raw = anchor[~fit] + fit_model.predict(x[~fit], num_threads=4)
        results[arm] = per_feed_ndcg(feed, y[~fit], ordinal(feed, item, raw))[1]
        print("fit", arm, flush=True)
    early = data["times"][~fit_slates] <= TUNE_END
    user = data["users"][~fit_slates]
    held_sizes = data["groups"][~fit_slates]
    scores = {}
    for key, mask in (("early", early), ("late", ~early)):
        short = mask & (held_sizes <= 50)
        maps = {}
        for arm in ("marginal", "placebo", "r02"):
            d = results["conditional"] - results[arm]
            maps[arm] = {
                "all": paired_statistics(d[mask], user[mask]),
                "short_delta": float(d[short].mean()),
                "order_oracle": float(np.maximum(d, 0)[mask].mean()),
            }
        scores[key] = {
            "feeds": int(mask.sum()), "short_feeds": int(short.sum()), "pairs": maps,
            "ndcg": {name: float(v[mask].mean()) for name, v in results.items()},
        }
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Destination JSON file")
    args = parser.parse_args()
    frame, known = load_frame()
    data = design(frame, known)
    fit = data["times"][data["row_group"]] <= FIT_END
    raw = raw_matrix(frame)
    if not np.isfinite(raw).all():
        raise ValueError("The raw feature holdout has nonfinite values")
    rank = marginal_ranks(raw, fit)
    margin, true, placebo, support, diagnostics = conditional_features(rank, frame, fit, data)
    print(json.dumps(diagnostics), flush=True)
    scores = rankers(frame, data, raw, rank, margin, true, placebo, support)
    result = {"fit_rows": int(fit.sum()), "histogram": diagnostics, "ranking": scores}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

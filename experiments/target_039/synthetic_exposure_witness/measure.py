"""Evaluate censoring controls when the synthetic exposure mask is known on real randomized feeds."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import checked_scores, digest, verify_official_labels
from experiments.target_039.new_signal.positive_regimes import (
    FIT_END, KEYS, PREPARED, R02, design, load_frame, ordinal, paired_bootstrap, per_feed_ndcg,
)
from experiments.target_039.strong_supervision.measure import objective

ROOT = Path(__file__).resolve().parents[3]
SID = ROOT / "solution/sid-next-item-20261118/per_feed.parquet"
RAW = Path("/tmp/avito-model-plan/real_val")
SEED = 20261119
FULL_PROBABILITY = .35
N_TREE = 64
THREADS = 3
ARMS = ("censor_zero", "oracle_mask", "anchor", "matched_count", "full_labels")
ORDERS = ("uniform", "r02_order")
FIELDS = ("f1", "f2", "f3", "f4", "f5")


def feed_hash(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def plans(data, selected):
    rng = np.random.default_rng(SEED)
    indices = np.flatnonzero(selected)
    widths = data["groups"][indices]
    full = rng.random(len(indices)) < FULL_PROBABILITY
    depth = np.where(full, widths, rng.integers(1, widths + 1))
    return indices, depth


def reveal(y, order, depth, rng):
    """Choose one common feed roster, then separate the synthetic observation interfaces."""
    n = len(order)
    visible = np.zeros(n, dtype=bool)
    visible[order[:depth]] = True
    native = y[order]
    cumulative = np.cumsum(native)
    trigger = np.flatnonzero(native & (cumulative >= 2) & (np.arange(1, n + 1) > cumulative))
    eligible_depth = int(trigger[0]) + 1 if len(trigger) else n + 1
    chance = FULL_PROBABILITY + (1 - FULL_PROBABILITY) * (n - eligible_depth + 1) / n if len(trigger) else 0.0
    if depth < eligible_depth:
        return None, chance

    observed = y & visible
    observed_positions = np.flatnonzero(observed[order])
    anchor_pos = int(observed_positions[-1])
    witness = order[anchor_pos]
    earlier = order[:anchor_pos]
    without_witness = np.arange(n) != witness
    given_positives = np.flatnonzero(observed & without_witness)
    possible_negatives = np.flatnonzero(~observed)
    k = int((~observed[earlier]).sum())
    if len(given_positives) < 1 or k < 1:
        raise ValueError("The selected feed must have both positive and negative labels before the anchor")
    matched = np.r_[given_positives, rng.choice(possible_negatives, k, replace=False)]
    masks = {
        "censor_zero": np.flatnonzero(without_witness),
        "oracle_mask": np.flatnonzero(visible & without_witness),
        "anchor": np.sort(earlier),
        "matched_count": np.sort(matched),
        "full_labels": np.flatnonzero(without_witness),
    }
    labels = {name: (y if name == "full_labels" else observed)[rows] for name, rows in masks.items()}
    for name in ARMS[:-1]:
        if not np.array_equal(masks[name][labels[name]], given_positives) or witness in masks[name]:
            raise ValueError("Every coarsened model must receive the same known targets and exclude the anchor")
    if (
        len(masks["matched_count"]) != len(masks["anchor"])
        or not np.array_equal(y[masks["oracle_mask"]], labels["oracle_mask"])
        or np.any(y[masks["anchor"]] != labels["anchor"])
    ):
        raise ValueError("Oracle visibility or matched-count implementation changed")
    evidence = {
        "raw_candidates": n, "truly_visible": int(visible.sum()), "native_positives": int(y.sum()),
        "observed_positives": int(observed.sum()), "censored_positives": int((y & ~visible).sum()),
        "known_negatives_after_anchor": int(depth - anchor_pos - 1),
        "anchor_position": anchor_pos,
    }
    return (masks, labels, evidence), chance


def coarsen(data, fit_slates, depth, mode):
    order_rng = np.random.default_rng(SEED + 1)
    control_rng = np.random.default_rng(SEED + 2)
    y = data["candidate_labels"].astype(bool)
    items = data["keys"][1]
    anchor_ranks = data["exact_r02"]
    pieces = {arm: {"rows": [], "sizes": [], "labels": []} for arm in ARMS}
    selected_ids, chance_sum, totals = [], 0.0, Counter()
    kept_width = Counter()
    for feed_index, prefix in zip(fit_slates, depth, strict=True):
        start, n = data["starts"][feed_index], data["groups"][feed_index]
        sl = slice(start, start + n)
        if mode == "uniform":
            positions = order_rng.permutation(n)
        else:
            positions = np.lexsort((items[sl], -anchor_ranks[sl]))
        example, chance = reveal(y[sl], positions, int(prefix), control_rng)
        chance_sum += chance
        if example is None:
            continue
        ids, labels, evidence = example
        totals.update(evidence)
        ident = data["feed_ids"][feed_index]
        selected_ids.append(ident)
        kept_width["short" if n <= 50 else "mid" if n <= 119 else "long"] += 1
        for arm, offsets in ids.items():
            value = pieces[arm]
            value["rows"].append(offsets + start)
            value["sizes"].append(len(offsets))
            value["labels"].append(labels[arm])
    if not selected_ids:
        raise ValueError(f"No fit feeds qualify under {mode}")
    joined = {
        arm: (np.concatenate(value["rows"]), np.asarray(value["sizes"]), np.concatenate(value["labels"]))
        for arm, value in pieces.items()
    }
    for arm, (rows, sizes, labels) in joined.items():
        if len(rows) != len(labels) or sum(sizes) != len(rows) or not np.all(np.diff(rows) > 0):
            raise ValueError(f"Invalid training row sequence for {arm}")
        np.testing.assert_array_equal(np.unique(data["keys"][0][rows]), selected_ids)
    report = {
        **totals, "eligible_chronological_fit_feeds": len(fit_slates),
        "synthetic_selected_feeds": len(selected_ids), "expected_selected_given_order_and_native_targets": chance_sum,
        "selected_feed_sha256": feed_hash(selected_ids), "selected_feeds_by_original_width": dict(kept_width),
        "arm_fit": {arm: {"rows": len(rows), "positive_labels": int(value.sum())}
                    for arm, (rows, _, value) in joined.items()},
    }
    return joined, report


def fit_scores(matrix, anchor, data, hold, recipe):
    output = {}
    for arm, (rows, sizes, labels) in recipe.items():
        starts = np.r_[0, np.cumsum(sizes)[:-1]]
        denom = np.add.reduceat(labels.astype(np.float64), starts)
        if denom.min() < 1:
            raise ValueError(f"Missing training positives for {arm}")
        positive = labels / np.repeat(denom, sizes)
        training = lgb.Dataset(matrix[rows], label=np.zeros(len(rows), np.float32))
        params = {
            "objective": objective(anchor[rows], positive, starts, sizes),
            "num_leaves": 15, "min_data_in_leaf": 256, "learning_rate": .035,
            "lambda_l2": 6.0, "max_bin": 63, "metric": "None", "num_threads": THREADS,
            "seed": SEED, "force_col_wise": True, "deterministic": True, "verbosity": -1,
        }
        model = lgb.train(params, training, num_boost_round=N_TREE)
        raw_score = anchor[hold] + model.predict(matrix[hold], num_threads=THREADS)
        feed, item = (values[hold] for values in data["keys"])
        output[arm] = ordinal(feed, item, raw_score)
        print(f"Fitted {arm} on {len(rows)} candidate rows", flush=True)
    return output


def evaluate(meta, expected, rank, base, incumbent, new):
    feed, item, target = (expected[col].to_numpy() for col in (*KEYS, "target"))
    early, users, gate = (meta[k].to_numpy() for k in ("tuning", "user_cluster", "sid_active"))
    lengths = meta["n_candidates"].to_numpy()
    values = {"r02": base, "sid": incumbent}
    for name, orders in new.items():
        values[name] = per_feed_ndcg(feed, target, orders)[1]
        blend = ordinal(feed, item, 3 * rank + orders)
        values[f"preserve_sid_{name}"] = np.where(gate, incumbent, per_feed_ndcg(feed, target, blend)[1])
    pairs = (
        ("anchor", "censor_zero"), ("anchor", "matched_count"), ("oracle_mask", "censor_zero"),
        ("anchor", "oracle_mask"), ("full_labels", "censor_zero"), ("full_labels", "oracle_mask"),
        ("anchor", "r02"), ("full_labels", "r02"),
    )
    policies = list(pairs) + [
        (f"preserve_sid_{a}", f"preserve_sid_{b}") for a, b in pairs if b != "r02"
    ] + [(f"preserve_sid_{a}", "sid") for a in ARMS]
    return {
        name: {
            "feeds": int(mask.sum()), "ndcg": {arm: float(value[mask].mean()) for arm, value in values.items()},
            "comparisons": {
                f"{a}_vs_{b}": paired_bootstrap((values[a] - values[b])[mask], users[mask]) for a, b in policies
            },
        }
        for name, mask in (("early", early), ("late", ~early),
                           ("early_short", early & (lengths <= 50)), ("late_short", ~early & (lengths <= 50)))
    }


def held_reference(data, prior):
    path = R02 / "ensemble-validation.parquet"
    expected = checked_scores(path, labels=True)
    verify_official_labels(expected, RAW)
    feed, item, target = (expected[col].to_numpy() for col in (*KEYS, "target"))
    ids, widths = np.unique(feed, return_counts=True)
    meta = pl.read_parquet(SID).sort("feed_id")
    np.testing.assert_array_equal(ids, meta["feed_id"].to_numpy())
    np.testing.assert_array_equal(ids, data["feed_ids"][~prior])
    np.testing.assert_array_equal(data["users"][~prior], meta["user_cluster"].to_numpy())
    np.testing.assert_array_equal(expected["tuning"], np.repeat(meta["tuning"].to_numpy(), widths))
    meta = meta.with_columns(
        pl.Series("n_candidates", widths), pl.Series("sid_active", (widths >= 51) & (widths <= 119)),
    )
    rank = ordinal(feed, item, expected["score"].to_numpy())
    base = per_feed_ndcg(feed, target, rank)[1]
    np.testing.assert_allclose(meta["r02"], base, rtol=0, atol=1e-12)
    incumbent = np.where(meta["sid_active"], meta["deployment_behavioral"], base)
    return expected, meta, rank, base, incumbent, {"r02": digest(path), "sid": digest(SID)}


def run():
    frame, raw_scores = load_frame()
    data = design(frame, raw_scores)
    prior = data["times"] <= FIT_END
    fit = prior & ~np.isin(data["users"], data["users"][~prior])
    hold = ~prior[data["row_group"]]
    raw_fit = (
        pl.scan_parquet(sorted((RAW / "impressions").glob("*.parquet")))
        .filter(pl.col("timestamp") <= FIT_END)
        .select(*KEYS, "target").explode("item_id", "target").sort(KEYS).collect()
    )
    if not raw_fit.equals(frame.filter(~hold).select(*KEYS, "target")):
        raise ValueError("Prepared randomized fit labels and keys differ from official raw data")
    expected, meta, rank, base, incumbent, source_sha = held_reference(data, prior)
    prepared = pl.read_parquet(sorted((PREPARED / "val").glob("*.parquet")), columns=[*KEYS, *FIELDS]).sort(KEYS)
    if not prepared.select(KEYS).equals(frame.select(KEYS)):
        raise ValueError("R numeric feature matrix differs from the prediction keys")
    matrix = np.column_stack((data["matrix"], prepared.select(FIELDS).to_numpy())).astype(np.float32)
    np.testing.assert_array_equal(rank, data["exact_r02"][hold])
    reference_fields = frame.filter(hold).select(pl.col(KEYS).cast(pl.Int64), "target")
    if not expected.select(*KEYS, "target").equals(reference_fields) or int(fit.sum()) != 7_533:
        raise ValueError("Held keys, labels or eligible training roster have changed")
    sources, depths = plans(data, fit)
    out = {"state": "completed", "source_sha256": source_sha, "held_candidates": len(expected),
           "depth_full_atom_probability": FULL_PROBABILITY, "fit_eligible_feeds": len(sources), "recipes": {}}
    for recipe in ORDERS:
        rows, summary = coarsen(data, sources, depths, recipe)
        print(json.dumps({"recipe": recipe, "synthetic": summary["synthetic_selected_feeds"]}), flush=True)
        predictions = fit_scores(matrix, data["anchor"], data, hold, rows)
        out["recipes"][recipe] = {"coarsening": summary, "validation": evaluate(meta, expected, rank, base, incumbent, predictions)}
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run()
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

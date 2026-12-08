"""Test frozen historical continuation models on randomized feeds."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.stats import rankdata

from experiments.target_039.action_trajectory.measure import (
    BASE_WIDTH, CONTEXT, FIELDS, MODELS, SEED, candidate_features, matched_history, unit_vectors,
)
from experiments.target_039.retrieval.measure import (
    FIT_END, KEYS, R02, TUNE_END, VAL, design, fit_logit, load_vectors,
    ordinal, paired_statistics, per_feed_ndcg,
)

ROOT = Path(__file__).resolve().parents[3]
SID = ROOT / "experiments/sid_next_item/segments/history-val.parquet"


def score_candidates(root, model_dir, threads):
    fields = [pl.col(f"history__{name}").list.head(CONTEXT) for name in FIELDS]
    feeds = (
        pl.scan_parquet(sorted((root / "impressions").glob("*.parquet")))
        .select("feed_id", "timestamp", "user_id", "target", *FIELDS[:3], *fields)
        .sort("feed_id")
        .collect()
    )
    vectors = load_vectors(root)
    rng = np.random.default_rng(SEED)
    columns, placebo_columns = [], []
    for ids, indexes, categories, *history in feeds.select(*FIELDS[:3], *fields).iter_rows():
        history_ids, history_indexes, history_categories, types, sources = map(np.asarray, history)
        geometry = unit_vectors(vectors, history_indexes)
        candidate_geometry = unit_vectors(vectors, indexes)
        candidate_geometry[np.asarray(ids) <= 0] = 0
        fake_types, fake_sources = matched_history(history_categories, types, sources, rng)
        data = (np.asarray(categories), candidate_geometry, history_ids, history_categories)
        columns.append(candidate_features(*data, types, sources, geometry))
        placebo_columns.append(candidate_features(*data, fake_types, fake_sources, geometry))
    x, fake = np.concatenate(columns), np.concatenate(placebo_columns)
    arrays = (x[:, :BASE_WIDTH], x, fake, x)
    result = feeds.select(*KEYS, "timestamp", "user_id", "target").explode("item_id", "target")
    return result.with_columns(
        pl.Series(name, lgb.Booster(model_file=str(model_dir / f"{name}.txt")).predict(a, num_threads=threads))
        for name, a in zip(MODELS, arrays, strict=True)
    ).sort(KEYS)


def evaluate(frame):
    fit, val = frame.filter(pl.col("timestamp") <= FIT_END), frame.filter(pl.col("timestamp") > FIT_END)
    x_fit, _, fit_starts, fit_counts = design(fit, True, MODELS)
    x_val, baseline_ranks, starts, sizes = design(val, False, MODELS)
    feed, item, target, user, timestamp = [val[name].to_numpy() for name in (*KEYS, "target", "user_id", "timestamp")]
    baseline = ordinal(feed, item, baseline_ranks)
    prior = pl.read_parquet(R02 / "ensemble-validation.parquet").sort(KEYS)
    if not val.select(*KEYS, "target").equals(prior.select(*KEYS, "target")):
        raise ValueError("Randomized reference keys or labels differ from raw validation")
    np.testing.assert_array_equal(baseline, prior["score"].to_numpy())
    ndcg = {"r02": per_feed_ndcg(feed, target, baseline)[1]}
    sid = pl.read_parquet(SID).sort("feed_id")
    np.testing.assert_array_equal(sid["feed_id"].to_numpy(), feed[starts])
    np.testing.assert_allclose(sid["r02"].to_numpy(), ndcg["r02"], rtol=0, atol=1e-12)
    mid = (sizes >= 51) & (sizes <= 119)
    incumbent = np.where(mid, sid["deployment_behavioral"].to_numpy(), ndcg["r02"])
    ndcg["incumbent"] = incumbent
    coefficients = {}
    variants = {"calibration_only": list(range(5))}
    for index, name in enumerate(MODELS):
        source = val[name].to_numpy()
        rank = np.concatenate([rankdata(source[left : left + n]) for left, n in zip(starts, sizes)])
        scores = ordinal(feed, item, 0.95 * baseline_ranks + 0.05 * rank)
        ndcg[f"fixed05_{name}"] = per_feed_ndcg(feed, target, scores)[1]
        variants[f"fit_{name}"] = [*range(5), 5 + index]
    for name, indices in variants.items():
        coef = fit_logit(x_fit[:, indices], fit_starts, fit_counts, fit["target"].to_numpy())
        scores = ordinal(feed, item, x_val[:, indices] @ coef)
        ndcg[name] = per_feed_ndcg(feed, target, scores)[1]
        coefficients[name] = coef.tolist()
    for arm in ("fixed05", "fit"):
        ndcg[f"{arm}_action_keep_sid"] = np.where(mid, incumbent, ndcg[f"{arm}_action"])
    comparisons = [
        (f"{arm}_action", f"{arm}_{control}")
        for arm in ("fixed05", "fit") for control in MODELS if control != "action"
    ]
    comparisons += [
        ("fit_action", "calibration_only"),
        ("fixed05_action", "r02"),
        ("fit_action", "r02"),
        ("fixed05_action_keep_sid", "incumbent"),
        ("fit_action_keep_sid", "incumbent"),
    ]
    cluster = np.where(user[starts] > 0, user[starts], -feed[starts].astype(np.int64) - 1)
    early = timestamp[starts] <= TUNE_END
    return {
        "fit_feeds": len(fit_starts),
        "coefficients": coefficients,
        "validation": {
            name: {
                "feeds": int(mask.sum()),
                "ndcg": {arm: float(value[mask].mean()) for arm, value in ndcg.items()},
                "contrasts": {
                    f"{arm}_vs_{control}": paired_statistics((ndcg[arm] - ndcg[control])[mask], cluster[mask])
                    for arm, control in comparisons
                },
            }
            for name, mask in (("early", early), ("late", ~early))
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    results = evaluate(score_candidates(VAL, args.model_dir, args.threads))
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(json.dumps({name: values["ndcg"] for name, values in results["validation"].items()}), flush=True)

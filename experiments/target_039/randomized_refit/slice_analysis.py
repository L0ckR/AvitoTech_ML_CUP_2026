"""Replay the fixed refit suffix and audit the three existing slate size ranges."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from experiments.neural_fulltrain_20261117.compare import digest, paired_bootstrap

RAW = Path("/tmp/avito-model-plan/real_val/impressions")
SID = ROOT / "solution/sid-next-item-20261118/per_feed.parquet"
RANGES = ((5, 50), (51, 119), (120, None))
BOOTSTRAP_SEED = 666
METADATA = ("feed_id", "timestamp", "user_id", "user_cluster")


def load_scores(path, impressions, sid_policy, plan):
    seed_columns = [f"{arm}_{seed}" for seed in plan["seeds"] for arm in plan["arms"]]
    metrics = (
        "r02",
        "sid_incumbent",
        "ensemble_control",
        "ensemble_expanded",
        "preserve_sid_control",
        "preserve_sid_expanded",
        *seed_columns,
    )
    frame = pl.read_parquet(path, columns=[*METADATA, "sid_active", *metrics]).sort(
        "feed_id"
    )
    if frame.schema["sid_active"] != pl.Boolean or any(frame.null_count().row(0)):
        raise ValueError("Comparison has invalid flags or null values")
    if not all(frame.schema[k].is_integer() for k in METADATA):
        raise ValueError("Expected integer feed keys and timestamps")
    values = frame.select(metrics).to_numpy()
    if (
        not np.isfinite(values).all()
        or values.min() < -1e-12
        or values.max() > 1 + 1e-12
    ):
        raise ValueError("Expected finite NDCG per feed")

    raw = (
        pl.scan_parquet(sorted(impressions.glob("*.parquet")))
        .filter(pl.col("timestamp") > plan["suffix"]["after_timestamp"])
        .select(
            "feed_id",
            "timestamp",
            "user_id",
            pl.col("item_id").list.len().alias("slate_size"),
        )
        .with_columns(pl.col("feed_id").cast(pl.Int64))
        .with_columns(
            pl.when(pl.col("user_id") > 0)
            .then(pl.col("user_id").cast(pl.Int64))
            .otherwise(-pl.col("feed_id") - 1)
            .alias("user_cluster")
        )
        .sort("feed_id")
        .collect()
    )
    frame = frame.with_columns(pl.col("feed_id", "user_cluster").cast(pl.Int64))
    if (
        len(raw) != plan["suffix"]["feeds"]
        or raw["feed_id"].n_unique() != len(raw)
        or not frame.select(METADATA).equals(raw.select(METADATA))
        or raw["slate_size"].null_count()
        or raw["slate_size"].min() < RANGES[0][0]
    ):
        raise ValueError("Comparison does not exactly match the official fixed suffix")
    active = raw["slate_size"].is_between(*RANGES[1]).to_numpy()
    if not np.array_equal(frame["sid_active"], active):
        raise ValueError("Published SID activation differs from the fixed 51–119 rule")
    published = (
        pl.read_parquet(sid_policy, columns=["feed_id", "r02", "deployment_behavioral"])
        .with_columns(pl.col("feed_id").cast(pl.Int64))
        .join(raw.select("feed_id"), on="feed_id", how="semi")
        .sort("feed_id")
    )
    if not published["feed_id"].equals(frame["feed_id"]):
        raise ValueError(
            "Published SID validation cache does not match the suffix keys"
        )
    np.testing.assert_allclose(published["r02"], frame["r02"], atol=1e-12, rtol=0)
    expected = np.where(active, published["deployment_behavioral"], published["r02"])
    np.testing.assert_allclose(expected, frame["sid_incumbent"], atol=1e-12, rtol=0)
    for arm in plan["arms"]:
        expected_policy = np.where(active, expected, frame[f"ensemble_{arm}"])
        np.testing.assert_allclose(
            expected_policy, frame[f"preserve_sid_{arm}"], atol=1e-12, rtol=0
        )
    return frame.with_columns(raw["slate_size"])


def contrast(frame, base, candidate):
    a, b = (frame[k].to_numpy() for k in (base, candidate))
    return {
        "baseline_ndcg": float(a.mean()),
        "candidate_ndcg": float(b.mean()),
        **paired_bootstrap(
            b - a, frame["user_cluster"].to_numpy(), seed=BOOTSTRAP_SEED
        ),
    }


def reconcile(path, result):
    expected = json.loads(path.read_text())
    if expected["state"] != "completed":
        raise ValueError("Expected completed assessor report")
    for name, value in result["suffix"].items():
        if expected["fixed_suffix"][name] != value:
            raise ValueError(f"Assessor suffix differs for {name}")
    for name in ("expanded_vs_matched_control", "expanded_vs_current_sid"):
        from_assessor = expected["equal_seed_ensembles"][name]
        for key in ("baseline_ndcg", "candidate_ndcg", "delta_ndcg", "ci95"):
            np.testing.assert_allclose(
                result[name][key], from_assessor[key], atol=1e-12, rtol=0
            )


def analyze(path, impressions, sid_policy, output):
    plan = json.loads((HERE / "protocol.json").read_text())
    frame = load_scores(path, impressions, sid_policy, plan)
    ranges = []
    for low, high in RANGES:
        length = pl.col("slate_size")
        mask = length.is_between(low, high) if high is not None else length >= low
        part = frame.filter(mask)
        if part.is_empty():
            raise ValueError(f"No held feeds in fixed range {low}–{high}")
        ranges.append(
            {
                "min_slate_size": low,
                "max_slate_size": high,
                "feeds": len(part),
                "candidates": int(part["slate_size"].sum()),
                "equal_rank_ensemble": contrast(
                    part, "ensemble_control", "ensemble_expanded"
                ),
                "per_seed": {
                    str(seed): contrast(part, f"control_{seed}", f"expanded_{seed}")
                    for seed in plan["seeds"]
                },
            }
        )
    main = contrast(frame, "ensemble_control", "ensemble_expanded")
    np.testing.assert_allclose(
        sum(r["feeds"] * r["equal_rank_ensemble"]["delta_ndcg"] for r in ranges)
        / len(frame),
        main["delta_ndcg"],
        atol=1e-12,
        rtol=0,
    )
    result = {
        "scope": "Descriptive slices on the single fixed suffix. No model selection.",
        "intervals": "Pointwise paired user-cluster bootstrap, equal feed weights, seeds held fixed.",
        "training_feeds": {
            arm: spec["unique_feeds"] for arm, spec in plan["arms"].items()
        },
        "seeds": plan["seeds"],
        "per_feed_sha256": digest(path),
        "sid_policy_sha256": digest(sid_policy),
        "suffix": {
            "after_timestamp": plan["suffix"]["after_timestamp"],
            "feeds": len(frame),
            "candidates": int(frame["slate_size"].sum()),
            "sid_active_feeds": int(frame["sid_active"].sum()),
        },
        "expanded_vs_matched_control": main,
        "expanded_vs_current_sid": contrast(
            frame, "sid_incumbent", "ensemble_expanded"
        ),
        "slate_sizes": ranges,
    }
    assessor = path.with_name("report.json")
    result["assessor_report_verified"] = assessor.is_file()
    if assessor.is_file():
        reconcile(assessor, result)
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if output is None:
        print(payload, end="")
    else:
        output.write_text(payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("per_feed", type=Path)
    parser.add_argument("--impressions", type=Path, default=RAW)
    parser.add_argument("--sid-policy", type=Path, default=SID)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    analyze(options.per_feed, options.impressions, options.sid_policy, options.output)

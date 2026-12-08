"""Forecast a candidate's f5 from strictly earlier production observations."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import digest


ROOT = Path("/tmp/avito-model-plan/real_val/impressions")
MANIFEST = Path("/tmp/avito-hindsight-expanded-039/inventory.json")
KEYS = ("feed_id", "item_id")
ITEM = ("item_id", "category_id")
STATE = ("f5", "f4", "t", "nP")
FIELDS = ("f51", "f52", "f41", "f42", "f4", "gap", "gap2", "category_id", "nP1", "nP2")
FIT_END, TUNE_END = 1790110848, 1790233728
WITNESS_CUTOFF = 1789603200
DAY = 86400


def read_randomized():
    files = sorted(ROOT.glob("*.parquet"))
    query = pl.scan_parquet(files)
    frame = query.select(
        "feed_id", "timestamp", "item_id", "category_id", "f4", "f5",
        pl.col("item_id").list.len().alias("size"),
    ).explode("item_id", "category_id", "f4", "f5").sort(KEYS).collect()
    if len(frame) != 1389971 or frame["feed_id"].n_unique() != 14423:
        raise ValueError("Unexpected official randomized candidate or feed count")
    if frame.select(pl.struct(KEYS).n_unique()).item() != len(frame):
        raise ValueError("Randomized candidate keys must be unique")
    return frame, {path.name: digest(path) for path in files}


def read_past(manifest, items, first_randomized):
    parts = []
    for name, record in sorted(manifest.items()):
        scan = pl.scan_parquet(record["path"])
        if int(scan.select(pl.col("timestamp").max()).collect().item()) >= first_randomized:
            raise ValueError(f"Production shard {name} is not earlier than randomized")
        rows = (
            scan.select("timestamp", "item_id", "category_id", "f4", "f5")
            .explode("item_id", "category_id", "f4", "f5")
            .filter((pl.col("item_id") > 0) & (pl.col("item_id").is_in(items) | training_sample()))
            .filter(pl.col("f4").is_finite() & pl.col("f5").is_finite())
            .with_columns((pl.col("timestamp") // DAY).alias("day"))
            .collect()
        )
        parts.append(rows)
    return (
        pl.concat(parts).group_by(*ITEM, "day").agg(
            pl.col("f5").median(), pl.col("f4").median(),
            pl.col("timestamp").median().alias("t"), pl.len().alias("nP"),
        ).sort(*ITEM, "day")
    )


def training_sample():
    return (pl.col("item_id") % 23) == 3


def add_gaps(frame, now):
    return frame.with_columns(
        ((pl.col(now) - pl.col("t1")) / DAY).alias("gap"),
        ((pl.col("t1") - pl.col("t2")) / DAY).alias("gap2"),
    )


def fit_forecast(settings, daily):
    pairs = daily.filter(training_sample())
    for lag in (1, 2):
        pairs = pairs.with_columns(
            *(pl.col(name).shift(lag).over(ITEM).alias(f"{name}{lag}") for name in STATE)
        )
    pairs = add_gaps(pairs.drop_nulls("t2"), "t").filter((pl.col("gap") > 0) & (pl.col("gap2") > 0))
    fit = pairs.filter((pl.col("t") < WITNESS_CUTOFF) & ((pl.col("item_id") % 5) != 4))
    witness = pairs.filter((pl.col("t") >= WITNESS_CUTOFF) & ((pl.col("item_id") % 5) == 4))
    if not len(fit) or not len(witness):
        raise ValueError("Production forecast and witness need populated temporal and ID splits")
    model = lgb.train(
        {
            "objective": "regression", "num_leaves": 12, "learning_rate": 0.055,
            "num_threads": settings.threads, "verbosity": -1, "force_col_wise": True,
            "deterministic": True, "seed": 666,
        },
        lgb.Dataset(fit.select(FIELDS).to_numpy(), label=fit["f5"].to_numpy()),
        num_boost_round=90,
    )
    actual = witness["f5"].to_numpy()
    reported = model.predict(witness.select(FIELDS).to_numpy(), num_threads=settings.threads)
    return model, {
        "fit_pairs": len(fit), "witness_pairs": len(witness),
        "fit_ids": fit["item_id"].n_unique(), "witness_ids": witness["item_id"].n_unique(),
        "fit_time_before": WITNESS_CUTOFF,
        "mae_stale": float(np.abs(witness["f51"].to_numpy() - actual).mean()),
        "mae_forecast": float(np.abs(reported - actual).mean()),
    }


def score_randomized(model, daily, raw, threads):
    last = (
        daily.group_by(ITEM, maintain_order=True).agg(
            pl.len().alias("days"),
            *(pl.col(name).last().alias(f"{name}1") for name in STATE),
            *(pl.col(name).slice(-2, 1).first().alias(f"{name}2") for name in STATE),
        ).filter(pl.col("days") >= 2)
    )
    covered = add_gaps(raw.join(last, on=ITEM, how="inner"), "timestamp").filter(
        pl.col("f4").is_finite() & pl.col("f5").is_finite()
    )
    if not len(covered) or not covered.select(((pl.col("gap") > 0) & (pl.col("gap2") > 0)).all()).item():
        raise ValueError("All joined production snapshots must be strictly earlier than their queries")
    value = model.predict(covered.select(FIELDS).to_numpy(), num_threads=threads).astype(np.float32)
    return covered.with_columns(
        pl.Series("predicted_f5", value),
        pl.Series("innovation", covered["f5"].to_numpy() - value),
    ).sort(KEYS)


def coverage(raw, scored):
    reports = {}
    for name, phase in (
        ("fit", pl.col("timestamp") <= FIT_END),
        ("early", (pl.col("timestamp") > FIT_END) & (pl.col("timestamp") <= TUNE_END)),
        ("late", pl.col("timestamp") > TUNE_END),
    ):
        cases = {}
        for label, mask in (("all", phase), ("short", phase & (pl.col("size") <= 50))):
            total = raw.filter(mask)
            joined = scored.filter(mask)
            actual = joined["f5"].to_numpy()
            cases[label] = {
                "queried_candidates": len(total), "covered_candidates": len(joined),
                "queried_feeds": total["feed_id"].n_unique(), "covered_feeds": joined["feed_id"].n_unique(),
                "mae_stale": float(np.abs(joined["f51"].to_numpy() - actual).mean()),
                "mae_forecast": float(np.abs(joined["innovation"].to_numpy()).mean()),
            }
        reports[name] = cases
    return reports


def run(settings):
    records = json.loads(MANIFEST.read_text())
    if len(records) != 62:
        raise ValueError("Expected 62 verified official production shards")
    raw, randomized_hashes = read_randomized()
    items = raw["item_id"].unique().implode()
    daily = read_past(records, items, int(raw["timestamp"].min()))
    model, witness = fit_forecast(settings, daily)
    scored = score_randomized(model, daily, raw, settings.threads)
    if scored.select(pl.struct(KEYS).n_unique()).item() != len(scored):
        raise ValueError("Historical lookup emitted duplicate randomized candidates")
    columns = (*KEYS, "f51", "f52", "gap", "gap2", "days", "predicted_f5", "innovation")
    partial = settings.output.with_suffix(".partial.parquet")
    scored.select(columns).write_parquet(partial)
    partial.replace(settings.output)
    witness_report = {
        "protocol_sha256": digest(Path(__file__).with_name("forecast-protocol.json")),
        "source_sha256": digest(__file__), "inventory_sha256": digest(MANIFEST),
        "verified_production_crc32": {name: record["crc32"] for name, record in sorted(records.items())},
        "randomized_impression_sha256": randomized_hashes, "outputs": list(columns),
        "forecast_sha256": digest(settings.output), "queried_rows": len(raw), "covered_rows": len(scored),
        "nonmatch": "Missing keyed rows, neutral after left join",
        "witness": witness, "coverage": coverage(raw, scored),
    }
    intermediate = settings.report.with_suffix(".partial.json")
    intermediate.write_text(json.dumps(witness_report, indent=2, allow_nan=False) + "\n")
    intermediate.replace(settings.report)
    print(json.dumps({"witness": witness, "coverage": witness_report["coverage"], "rows": len(scored)}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--report", type=Path, required=True)
    cli.add_argument("--threads", type=int, default=3)
    run(cli.parse_args())

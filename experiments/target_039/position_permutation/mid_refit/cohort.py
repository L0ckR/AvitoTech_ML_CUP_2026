"""Apply the archived position-permutation filter to 51–119 items and match train feeds."""
import json
from pathlib import Path

import polars as pl

from experiments.target_039.position_permutation.refit.match import SEED, build_pairs, digest

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
INVENTORY = Path("/tmp/avito-position-refit/raw-inventory.json")
VAL = Path("/tmp/avito-model-plan/real_val/impressions")


def select_pool():
    source = SOURCE / "per_feed.parquet"
    prior = json.loads((SOURCE / "results.json").read_text())
    scoring = json.loads((SOURCE / "scoring.json").read_text())
    if digest(source) != prior["per_feed_sha256"] or digest(SOURCE / "position_teacher.txt") != scoring["model_sha256"]:
        raise ValueError("Archived position model or permutation scores changed")
    per = pl.read_parquet(source).filter(pl.col("size").is_between(51, 119)).sort("feed_id")
    selected = per.filter(pl.col("central80")).select("feed_id", "timestamp", "size", "user_id")
    reference = prior["by_size"]["51-119"]
    if (per["feed_id"].n_unique(), len(per), len(selected), selected["size"].sum()) != (
        reference["feeds"], reference["feeds"], reference["central80"], reference["selected_candidates"]
    ) or not per["informative"].all() or not (per["length_band"] == "51-119").all():
        raise ValueError("Archived 51–119 calibration or selection mismatch")
    threshold = pl.col("observed_pit").is_between(.1, .9, closed="left")
    if not per.select((threshold == pl.col("central80")).all()).item():
        raise ValueError("Central decision disagrees with individual feed percentile")
    held = pl.scan_parquet(sorted(VAL.glob("*.parquet"))).select("feed_id", "user_id", "timestamp").collect()
    known_overlap = set(per["user_id"]) & set(held["user_id"])
    if any(uid > 0 for uid in known_overlap) or set(per["feed_id"]) & set(held["feed_id"]):
        raise ValueError("Overlap with official validation by feed or known user")
    if not scoring["metadata"]["early_after_user_exclusions"]["max_timestamp"] < per["timestamp"].min() <= per["timestamp"].max() < held["timestamp"].min():
        raise ValueError("The teacher fit, eligible training and validation time ranges overlap")
    outfile = HERE / "cohort-selected.parquet"
    selected.write_parquet(outfile, compression="zstd")
    if not selected.equals(pl.read_parquet(outfile)):
        raise ValueError("Could not seal selected feeds before reading outcomes")
    return per, reference


def read_raw(roster):
    ids = roster["feed_id"].implode()
    records = []
    inventory = json.loads(INVENTORY.read_text())
    for name, filename in sorted(inventory.items()):
        records.append(
            pl.scan_parquet(filename).filter(pl.col("feed_id").is_in(ids))
            .select("feed_id", "timestamp", "user_id", pl.col("item_id").list.len().alias("size"),
                    pl.col("target").list.len().alias("labels"),
                    pl.col("target").list.eval(pl.element().cast(pl.Int32)).list.sum().alias("positives"),
                    pl.col("pos").list.n_unique().alias("distinct_positions"),
                    pl.col("target").list.eval(pl.element().is_in([0, 1]).fill_null(False)).list.all().alias("binary"),
                    pl.lit(int(name.split("-")[1]), dtype=pl.Int32).alias("shard")).collect()
        )
    raw = pl.concat(records).sort("feed_id")
    common = ["feed_id", "timestamp", "user_id", "size"]
    if not raw.select(common).equals(roster.select(common)) or raw.null_count().to_numpy().any():
        raise ValueError("Raw impressions and archived score roster disagree")
    if not raw.select(((pl.col("size") == pl.col("labels")) & (pl.col("size") == pl.col("distinct_positions"))
                       & (pl.col("positives") > 0) & pl.col("binary")).all()).item():
        raise ValueError("Raw train feed has invalid positions or targets")
    return raw.select(*common, "positives", "shard").with_columns(roster["central80"].alias("conservative"))


def main():
    roster, calibration = select_pool()
    raw = read_raw(roster)
    pairs, exact, same_pos = build_pairs(raw)
    expected = roster.filter(pl.col("central80"))["feed_id"]
    if not expected.equals(pairs["selected_feed_id"]) or set(pairs["control_feed_id"]) & set(expected):
        raise ValueError("Frozen selection differs from matched selected feeds or overlaps with control")
    size_diff = (pairs["selected_size"].cast(pl.Int32) - pairs["control_size"].cast(pl.Int32)).abs()
    positive_diff = (pairs["selected_positives"] - pairs["control_positives"]).abs()
    if (positive_diff == 0).sum() != same_pos or ((positive_diff == 0) & (size_diff == 0)).sum() != exact:
        raise ValueError("Matching accuracy differs from pairwise records")
    out = HERE / "pairs.parquet"
    pairs.write_parquet(out, compression="zstd")
    if not pairs.equals(pl.read_parquet(out)):
        raise ValueError("Could not read back all matched pairs")
    report = {
        "roster_sha256": digest(SOURCE / "per_feed.parquet"), "selected_sha256": digest(HERE / "cohort-selected.parquet"),
        "pairs_sha256": digest(out), "random_seed": SEED, "raw_train_shards": int(raw["shard"].n_unique()),
        "population": "All archived eligible train feeds 51–119 in 64 prepared shards; no official val feed or known user in common.",
        "selection": "Archived conditional permutation percentile in [0.1, 0.9), computed before targets; use central80 for the requested transfer.",
        "calibration": {k: calibration[k] for k in ("paired_win", "random_central80_fraction", "mixed_25_rejection", "mixed_50_rejection")},
        "previous_minimum_synthetic_power": .8,
        "cohort": {"total": len(raw), "selected": len(pairs), "available_controls": len(raw) - len(pairs),
                   "selected_share": len(pairs) / len(raw)},
        "matching": {"same_size_and_positives": exact, "same_positives": same_pos,
                     "mean_absolute_size_diff": size_diff.mean(), "max_absolute_size_diff": size_diff.max(),
                     "sum_absolute_positive_diff": positive_diff.sum(), "max_absolute_positive_diff": positive_diff.max()},
    }
    for arm in ("selected", "control"):
        report[arm] = {k: pairs[f"{arm}_{k}"].sum() for k in ("size", "positives")}
        report[arm].update(first_timestamp=pairs[f"{arm}_timestamp"].min(), last_timestamp=pairs[f"{arm}_timestamp"].max())
    (HERE / "cohort.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

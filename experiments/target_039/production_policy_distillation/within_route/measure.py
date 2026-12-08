"""Test supervised original ordering only within comparable candidate routes."""

import argparse
import json
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from experiments.neural_fulltrain_20261117.compare import checked_scores, digest, verify_official_labels
from experiments.target_039.production_policy_distillation.measure import (
    COMMON, FEATURES, FIT_END, KEYS, PREPARED, R02, SEED, TUNE_END,
    design, load_frame, objective, order_recovery, ordinal, paired_bootstrap,
    per_feed_ndcg, shuffled_in_feed,
)

VAL = Path("/tmp/avito-model-plan/real_val")
SID_CACHE = ROOT / "solution/sid-next-item-20261118/per_feed.parquet"
PROTOCOL_FILE = HERE / "protocol.json"
PROTOCOL = json.loads(PROTOCOL_FILE.read_text())
PRODUCTION, RANDOMIZED = (PROTOCOL[phase] for phase in ("production", "randomized"))
ROUTE = tuple(PRODUCTION["strata"])
THREADS = PROTOCOL["threads"]
PARAMS = dict(COMMON, num_threads=THREADS)
TEACHERS = ("true", "permuted")


def load_reference():
    path = R02 / "ensemble-validation.parquet"
    hashes = {"r02": digest(path), "sid": digest(SID_CACHE)}
    if hashes != {"r02": "a6c4710d306f0e4798ce70d7bab35a5c55e2194bef5a8adc0e52578e839d95db",
                  "sid": "eeae973dcdc50fa39819dd014849b4021fd5f52f6f5642fd79b90d62ed383108"}:
        raise ValueError("Expected the original r02 and SID")
    expected = checked_scores(path, labels=True)
    verify_official_labels(expected, VAL)
    feed, item, y = (expected[field].to_numpy() for field in (*KEYS, "target"))
    baseline = ordinal(feed, item, expected["score"])
    official_feed, baseline_ndcg = per_feed_ndcg(feed, y, baseline)
    meta = pl.read_parquet(SID_CACHE).sort("feed_id")
    np.testing.assert_array_equal(official_feed, meta["feed_id"])
    np.testing.assert_allclose(baseline_ndcg, meta["r02"], atol=1e-12)
    sizes = expected.group_by("feed_id").len().sort("feed_id")["len"]
    meta = meta.with_columns(sizes.is_between(*RANDOMIZED["sid_preserved_candidate_counts"]).alias("sid_active"))
    if len(expected) != RANDOMIZED["held_candidates"] or meta["sid_active"].sum() != 1_895:
        raise ValueError("Unexpected official held candidate count or SID gate")
    incumbent = np.where(meta["sid_active"], meta["deployment_behavioral"], baseline_ndcg)
    return expected, meta, baseline, baseline_ndcg, incumbent, hashes

def route_keys(frame):
    return frame.with_columns(
        (pl.col("f2") == 0).alias("f2_default"),
        (pl.col("f5") == 0).alias("f5_default"),
    )


def teacher_source():
    n_shards = PRODUCTION["prepared_shards"]
    paths = sorted((PREPARED / "train").glob("*.parquet"))[:n_shards]
    if len(paths) != n_shards:
        raise ValueError("Expected the same 24 official feature shards as the previous global policy probe")
    hold_index = PRODUCTION["held_shard_index_modulo_6"]
    train = [p for i, p in enumerate(paths) if i % 6 != hold_index]
    held = [p for i, p in enumerate(paths) if i % 6 == hold_index]
    randomized = pl.scan_parquet(sorted((VAL / "impressions").glob("*.parquet")))
    protected = (
        randomized.filter((pl.col("timestamp") > FIT_END) & (pl.col("user_id") > 0)).select("user_id").unique().collect()
    )
    last = pl.scan_parquet(paths).select(pl.col("timestamp").max()).collect().item()
    first_random = randomized.select(pl.col("timestamp").min()).collect().item()
    cutoff = last - PRODUCTION["held_days"] * 86_400
    frames = []
    for files, period in ((train, pl.col("timestamp") <= cutoff), (held, pl.col("timestamp") > cutoff)):
        selected = (
            pl.scan_parquet(files).select(*KEYS, "timestamp", "user_id", "pos", *FEATURES)
            .filter(period & ((pl.col("feed_id").cast(pl.Int64) % PRODUCTION["feed_id_modulus"]) == 0))
            .join(protected.lazy(), on="user_id", how="anti").collect()
        )
        if selected.select(pl.struct("feed_id", "pos").n_unique()).item() != len(selected):
            raise ValueError("Need unique original positions within each feed")
        frames.append(selected)
    if not (frames[0]["timestamp"].max() < frames[1]["timestamp"].min() <= last < first_random):
        raise ValueError("P teacher can only use earlier production impressions")
    if set(frames[0]["feed_id"].unique()) & set(frames[1]["feed_id"].unique()):
        raise ValueError("Overlapping P feed keys")
    return frames, cutoff, last, first_random


def arrange(frame):
    return (
        route_keys(frame)
        .with_columns(pl.len().over(*ROUTE).alias("route_size"))
        .filter(pl.col("route_size") >= PRODUCTION["minimum_stratum_size"])
        .sort(*ROUTE, "pos", "item_id")
        .with_columns(
            (1. - (pl.col("pos").rank().over(*ROUTE) - .5) / pl.col("route_size")).alias("relative"),
            pl.struct(ROUTE).rle_id().alias("group"),
        )
    )


def train_teachers():
    (fit_all, held_all), cutoff, last, first_r = teacher_source()
    fit, held = map(arrange, (fit_all, held_all))
    fit_groups, sizes = np.unique(fit["group"].to_numpy(), return_counts=True)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    raw_percentile = fit["relative"].to_numpy()
    labels = np.floor(PRODUCTION["relevance_grades"] * raw_percentile).astype(np.int32)
    control = shuffled_in_feed(labels, np.r_[starts, len(labels)])
    np.testing.assert_array_equal(np.add.reduceat(labels, starts), np.add.reduceat(control, starts))
    teacher = PRODUCTION["teacher"].copy()
    rounds = teacher.pop("num_boost_round")
    params = {**PARAMS, **teacher}
    matrix = fit.select(FEATURES).cast(pl.Float32).to_numpy(order="c")
    held_x = held.select(FEATURES).cast(pl.Float32).to_numpy(order="c")
    models = {}
    for name, chosen in zip(TEACHERS, (labels, control), strict=True):
        data = lgb.Dataset(matrix, label=chosen, group=sizes, categorical_feature=[0])
        models[name] = lgb.train(params, data, num_boost_round=rounds)
        print("fit P", name, flush=True)
    scores = {name: model.predict(held_x, num_threads=THREADS) for name, model in models.items()}
    recovery = order_recovery(held["group"].to_numpy(), held["relative"].to_numpy(), scores)
    for value in recovery.values():
        del value["rmse_of_percentile"]   # LambdaRank scores have no percentile scale.
    report = {
        "fit_feeds_full": fit_all["feed_id"].n_unique(), "fit_rows_full": len(fit_all),
        "fit_feeds_supported": fit["feed_id"].n_unique(),
        "fit_rows_supported": len(fit), "fit_routes": len(fit_groups),
        "held_feeds_full": held_all["feed_id"].n_unique(), "held_rows_full": len(held_all),
        "held_feeds_supported": held["feed_id"].n_unique(), "held_rows_supported": len(held),
        "held_routes": held["group"].n_unique(), "cutoff": cutoff, "last_production": last,
        "first_randomized": first_r, "control_fraction_different_labels": float((labels != control).mean()),
        "held": recovery,
    }
    return models, report


def route_extra(official, prediction):
    frame = route_keys(official).with_columns(pl.Series("score", prediction))
    return frame.with_columns(
        (pl.col("score") - pl.col("score").mean().over(*ROUTE)).alias("centered"),
        ((pl.col("score").rank(method="average").over(*ROUTE) - .5) /
         pl.len().over(*ROUTE) - .5).alias("relative_rank"),
    ).select("centered", "relative_rank").to_numpy(order="c")


def readout(models):
    frame, raw = load_frame()
    official = pl.read_parquet(sorted((PREPARED / "val").glob("*.parquet")), columns=[*KEYS, *FEATURES]).sort(KEYS)
    if not frame.select(KEYS).equals(official.select(KEYS)):
        raise ValueError("R OOF and teacher features differ")
    data = design(frame, raw)
    old = data["times"] <= FIT_END
    known_users = frame["user_id"].to_numpy()[data["starts"]]
    eligible = old & ((known_users <= 0) | ~np.isin(known_users, known_users[~old]))
    if eligible.sum() != RANDOMIZED["eligible_fit_feeds"]:
        raise ValueError("R fit feed counts changed")
    group = data["row_group"]
    widths = data["groups"]
    sizes = widths[eligible]
    source = eligible[group]
    destination = ~old[group]
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    label = data["candidate_labels"]
    targets = label[source] / np.repeat(np.add.reduceat(label[source], starts), sizes)
    p_inputs = official.select(FEATURES).cast(pl.Float32).to_numpy(order="c")
    x = np.column_stack((data["matrix"], p_inputs)).astype(np.float32)
    anchor = data["anchor"]
    feed, item = (value[destination] for value in data["keys"])
    expected, meta, baseline, r02_ndcg, incumbent, hashes = load_reference()
    official_labels = expected.select(*KEYS, "target")
    if not frame.filter(destination).select(*KEYS, "target").cast(official_labels.schema).equals(official_labels):
        raise ValueError("R candidates and labels differ from official held forecasts")
    np.testing.assert_array_equal(data["exact_r02"][destination], baseline)
    np.testing.assert_array_equal(data["users"][~old], meta["user_cluster"].to_numpy())
    gate = meta["sid_active"].to_numpy()
    y = label[destination]
    readout = RANDOMIZED["readout"].copy()
    rounds = readout.pop("num_boost_round")
    params = {**PARAMS, **readout, "objective": objective(anchor[source], targets, starts, sizes)}
    blend_weight = RANDOMIZED["blend_weight"]
    scores = {"r02": r02_ndcg, "sid": incumbent}
    for name in ("base", *TEACHERS):
        values = x
        if name != "base":
            prior = models[name].predict(p_inputs, num_threads=THREADS)
            values = np.column_stack((x, route_extra(official, prior))).astype(np.float32)
        dataset = lgb.Dataset(values[source], np.zeros(int(source.sum()), dtype=np.float32))
        model = lgb.train(params, dataset, num_boost_round=rounds)
        ranking = ordinal(feed, item, anchor[destination] + model.predict(values[destination], num_threads=THREADS))
        scores[name] = per_feed_ndcg(feed, y, ranking)[1]
        blend = ordinal(feed, item, ((1 - blend_weight) / blend_weight) * baseline + ranking)
        scores[f"gated_{name}"] = np.where(gate, incumbent, per_feed_ndcg(feed, y, blend)[1])
        print("fit R", name, flush=True)
    users = meta["user_cluster"].to_numpy()
    early = meta["tuning"].to_numpy()
    np.testing.assert_array_equal(early, data["times"][~old] <= TUNE_END)
    if (early.sum(), (~early).sum()) != (RANDOMIZED["early_feeds"], RANDOMIZED["late_feeds"]):
        raise ValueError("Unexpected chronological wave sizes")
    pairs = [
        ("true", "permuted"), ("true", "base"), ("true", "r02"),
        ("gated_true", "gated_permuted"), ("gated_true", "gated_base"), ("gated_true", "sid"),
        ("gated_base", "sid"),
    ]
    return {
        "fit_feeds": int(eligible.sum()), "source_sha256": hashes, "waves": {
            wave: {
                "feeds": int(take.sum()),
                "ndcg": {name: float(value[take].mean()) for name, value in scores.items()},
                "contrasts": {
                    f"{a}_vs_{b}": paired_bootstrap(
                        (scores[a] - scores[b])[take], users[take], count=RANDOMIZED["paired_user_bootstrap_draws"]
                    )
                    for a, b in pairs
                },
            }
            for wave, take in (("early", early), ("late", ~early))
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if (PROTOCOL["seed"], RANDOMIZED["fit_end"], RANDOMIZED["tune_end"]) != (SEED, FIT_END, TUNE_END):
        raise ValueError("Seed and chronological boundaries must match the shared experiment")
    models, p = train_teachers()
    print(p, flush=True)
    result = {
        "teacher_target": "Within (feed, category, f2==0, f5==0) relative rank of original position in 8 grades",
        "randomized_teacher_features": ["within-stratum centered score", "within-stratum normalized score rank"],
        "experiment_seed": SEED, "route": ROUTE, "protocol": {"fit_end": FIT_END, "tune_end": TUNE_END},
        "production": p, "randomized": readout(models), "source_sha256": digest(Path(__file__)),
        "protocol_sha256": digest(PROTOCOL_FILE),
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

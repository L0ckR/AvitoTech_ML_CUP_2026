"""Transfer production supervision on exact zero-f2 category sublists to randomized feeds."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import lightgbm as lgb
import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parent / "new_signal")]

from category_slots import Slots, create_objective
from experiments.neural_fulltrain_20261117.compare import digest
from experiments.target_039.early_slot_supervision.measure import BASE, FEATURES, PREPARED
from experiments.target_039.f2_zero_specialist.measure import rows_from_raw, SID
from experiments.target_039.new_signal.positive_regimes import (
    FIT_END, R02, TUNE_END, design, load_frame, ordinal, paired_bootstrap, per_feed_ndcg, score_frame,
)
from experiments.target_039.strong_supervision.measure import objective

SEED = 20261119
DAY = 86400
REFERENCE_SHA = "1f8cd5daf5fdf966f387c701db5f9c7cb6fbd06136c1cf70fc1afbbbf1380496"
TORCH_PYTHON = Path("/home/lockr/projects/rsna-knee-clean-baseline/.venv/bin/python")
BOUNDS = (0, 2, 4, 9, 19, 39, 79, 159)
GROUP = ("feed_id", "category_id")
METADATA = (*GROUP, "item_id", "user_id", "timestamp", "target", "pos")
HELD_NATIVE = ("first", "second")


def read_production_shard(path, known_r, raw_path):
    frame = pl.read_parquet(path, columns=list(dict.fromkeys((*METADATA, *FEATURES))))
    if raw_path:
        fields = (*METADATA, "f2")
        raw = pl.read_parquet(raw_path, columns=list(fields)).explode(
            "item_id", "category_id", "target", "pos", "f2",
        ).select(pl.col(key).cast(frame.schema[key]) for key in fields).sort("feed_id", "pos", "item_id")
        check = frame.select(fields).sort("feed_id", "pos", "item_id")
        if not raw.equals(check):
            raise ValueError(f"Mismatched keys, labels or f2 in {path.name}")
    frame = frame.filter((pl.col("user_id") > 0) & ~pl.col("user_id").is_in(known_r.implode()))
    frame = frame.with_columns(
        pl.col("pos").max().over("feed_id").alias("last_position"),
        (pl.col("timestamp") // DAY).alias("day"),
        (pl.col("user_id").hash(seed=SEED) % 5 == 0).alias("held_user"),
        pl.len().over("feed_id", "item_id").alias("occurrences"),
    ).filter(
        (pl.col("last_position") - pl.col("pos") >= 4)
        & (pl.col("item_id") > 0) & (pl.col("category_id") > 0) & (pl.col("occurrences") == 1),
    )
    frame = frame.with_columns(
        pl.when(~pl.col("held_user") & (pl.col("day") < 20712)).then(0)
        .when(pl.col("held_user") & pl.col("day").is_between(20713, 20714)).then(1)
        .when(pl.col("held_user") & (pl.col("day") == 20715)).then(2)
        .otherwise(None).alias("split"),
    ).filter(pl.col("split").is_not_null())
    eligible = frame.filter(pl.col("f2") == 0).group_by(GROUP).agg(
        pl.len().alias("zero_candidates"), pl.col("target").sum().alias("zero_positives"),
    ).filter((pl.col("zero_positives") > 0) & (pl.col("zero_positives") < pl.col("zero_candidates")))
    return frame.join(eligible.select(GROUP), on=list(GROUP), how="semi").select(
        *dict.fromkeys((*METADATA, *FEATURES, "split")),
    )


def production(manifest):
    paths = sorted((PREPARED / "train").glob("*.parquet"))
    if len(paths) != 64:
        raise ValueError("Expected all 64 prepared production shards")
    known = pl.scan_parquet(sorted((PREPARED / "val").glob("*.parquet"))).select("user_id").unique().collect()["user_id"]
    known = known.filter(known > 0)
    checked = [p.name for p in paths if p.name in manifest]
    data = pl.concat([
        read_production_shard(path, known, manifest.get(path.name, {}).get("path")) for path in paths
    ]).sort(*GROUP, "pos", "item_id")
    train = data.filter(pl.col("split") == 0)
    held = {name: data.filter(pl.col("split") == i) for i, name in enumerate(HELD_NATIVE, 1)}
    fit_users = set(train["user_id"])
    if any(fit_users & set(part["user_id"]) for part in held.values()) or fit_users & set(known):
        raise ValueError("Production training users overlap native or randomized validation")
    return train, held, [path.name for path in paths], checked


def position_bucket(frame):
    return np.searchsorted(BOUNDS, frame["pos"].to_numpy(), side="left")


def groups(frame):
    if frame.is_empty():
        raise ValueError("Empty category sublist cohort")
    keys = frame.select(GROUP).to_numpy()
    starts = np.r_[0, np.flatnonzero(np.any(np.diff(keys, axis=0), axis=1)) + 1]
    sizes = np.diff(np.r_[starts, len(frame)])
    return starts, sizes


def placebo_mask(frame, zero):
    starts, sizes = groups(frame)
    cells = np.repeat(np.arange(len(starts)), sizes) * 18 + 2 * position_bucket(frame) + frame["target"].to_numpy()
    order = np.argsort(cells, kind="stable")
    strata = np.split(order, np.flatnonzero(np.diff(cells[order])) + 1)
    selected = np.zeros(len(frame), dtype=bool)
    rng = np.random.default_rng(SEED)
    for members in strata:
        needed = int(zero[members].sum())
        if needed:
            offered = np.r_[rng.permutation(members[~zero[members]]), rng.permutation(members[zero[members]])]
            selected[offered[:needed]] = True
    np.testing.assert_array_equal(np.bincount(cells[selected], minlength=cells.max() + 1),
                                  np.bincount(cells[zero], minlength=cells.max() + 1))
    if np.array_equal(selected, zero):
        raise ValueError("Empty production intervention after matching the position buckets and labels")
    return selected


def position_offsets(r02, torch_python):
    source = r02 / "seed-666/pretrain-last.pt"
    if digest(source) != REFERENCE_SHA:
        raise ValueError("Expected the original r02 archived position embedding")
    # The installed binary CatBoost and PyTorch environments use different Python versions.
    reader = """
import json
import sys
import torch

state = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
print(json.dumps(state["position_bias_state"]["weight"].flatten().tolist()))
"""
    output = subprocess.run([str(torch_python), "-c", reader, str(source)], check=True, capture_output=True, text=True)
    weights = np.array(json.loads(output.stdout), dtype=np.float32)
    if not np.isfinite(weights).all() or len(weights) != len(BOUNDS) + 1:
        raise ValueError("Invalid frozen production position offsets")
    return weights


def targets(frame):
    starts, sizes = groups(frame)
    labels = frame["target"].to_numpy()
    positives = np.add.reduceat(labels, starts)
    if not np.all((positives > 0) & (positives < sizes)):
        raise ValueError("Expected opposite outcomes in each supervised category sublist")
    return labels / np.repeat(positives, sizes), starts, sizes


def fit_teachers(train, offset, threads):
    zero = train["f2"].to_numpy() == 0
    matched = placebo_mask(train, zero)
    models, provenance = {}, {}
    for name, rows in (("exact", zero), ("matched", matched), ("pool", np.ones(len(train), dtype=bool))):
        actual = train.filter(rows)
        expected, starts, sizes = targets(actual)
        anchor = offset[position_bucket(actual)]
        inputs = actual.select(FEATURES).to_numpy(order="c")
        options = dict(
            BASE, objective=objective(anchor, expected, starts, sizes), num_leaves=31,
            min_data_in_leaf=128, learning_rate=0.05, lambda_l2=5., num_threads=threads,
        )
        sample = lgb.Dataset(inputs, np.zeros(len(actual), dtype=np.float32), categorical_feature=[0])
        models[name] = lgb.train(options, sample, num_boost_round=96)
        provenance[name] = {"lists": len(starts), "rows": len(actual),
                            "positive_rows": int(actual["target"].sum()), "feeds": actual["feed_id"].n_unique()}
        print("Production teacher", name, provenance[name], flush=True)
    if provenance["exact"] != provenance["matched"]:
        raise ValueError("Matched P arms lost support equivalence")
    return models, provenance, float((zero & matched).sum() / zero.sum())


def native_score(models, cohorts, offset, threads):
    values = {}
    for wave, frame in cohorts.items():
        actual = frame.filter(pl.col("f2") == 0)
        y, starts, sizes = targets(actual)
        users = actual["user_id"].to_numpy()[starts]
        anchor = offset[position_bucket(actual)]
        inputs = actual.select(FEATURES).to_numpy(order="c")
        losses = {}
        for arm, model in models.items():
            score = model.predict(inputs, num_threads=threads) + anchor
            stable = score - np.repeat(np.maximum.reduceat(score, starts), sizes)
            losses[arm] = np.log(np.add.reduceat(np.exp(stable), starts)) - np.add.reduceat(y * stable, starts)
        values[wave] = {
            "lists": len(starts), "rows": len(actual), "users": len(np.unique(users)),
            "native_listnet": {name: float(loss.mean()) for name, loss in losses.items()},
            "contrasts": {},
        }
        for arm in ("matched", "pool"):
            summary = paired_bootstrap(losses["exact"] - losses[arm], users)
            values[wave]["contrasts"][f"exact_vs_{arm}"] = {
                "delta_listnet": summary["delta_ndcg"], "ci95": summary["ci95"],
            }
    return values


def randomized_transfer(models, r02, production_end, threads):
    frame, raw = load_frame()
    if production_end >= frame["timestamp"].min():
        raise ValueError("Production support must precede every randomized feed")
    numeric = rows_from_raw(frame)
    same_core = pl.read_parquet(sorted((PREPARED / "val").glob("*.parquet")), columns=["feed_id", "item_id", *FEATURES]).sort("feed_id", "item_id")
    if not same_core.select("feed_id", "item_id").equals(frame.select("feed_id", "item_id")):
        raise ValueError("Production teacher features do not align to randomized source keys")
    data = design(frame, raw)
    feed, item = data["keys"]
    row_groups, sizes, times, users, y, base, anchor = (
        data[name] for name in ("row_group", "groups", "times", "users", "candidate_labels", "exact_r02", "anchor")
    )
    held = times > FIT_END
    fit = ~held & ~np.isin(users, users[held & (users > 0)])
    fit_rows, held_rows = fit[row_groups], held[row_groups]
    if (int(fit.sum()), int(held.sum()), int(held_rows.sum())) != (7533, 6880, 662210):
        raise ValueError("Randomized split or eligible users changed")
    np.testing.assert_array_equal(base[held_rows], score_frame(r02 / "ensemble-validation.parquet", frame.filter(held_rows)))
    category = frame["category_id"].to_numpy().astype(np.int16)
    fit_slots = Slots(feed[fit_rows], item[fit_rows], category[fit_rows], base[fit_rows])
    positives, negatives, _ = fit_slots.comparisons(y[fit_rows])
    fit_groups = np.repeat(np.arange(int(fit.sum())), sizes[fit])
    residual_objective = create_objective(
        fit_slots, positives, negatives, fit_groups, sizes[fit], data["idcg"][fit], anchor[fit_rows], "uniform_pairs",
    )
    teacher_input = same_core.select(FEATURES).to_numpy(order="c")
    np.testing.assert_array_equal(teacher_input[:, FEATURES.index("f2")], numeric[:, 1])
    common = np.column_stack((data["matrix"], teacher_input)).astype(np.float32)
    opts = dict(
        BASE, objective=residual_objective, num_leaves=15, min_data_in_leaf=256,
        learning_rate=0.035, lambda_l2=6., num_threads=threads,
    )
    f, i, labels, ranks = (v[held_rows] for v in (feed, item, y, base))
    zero = numeric[held_rows, 1] == 0
    actual_slots = Slots(f, i, np.where(zero, category[held_rows] + 1, 0), ranks)
    base_ndcg = per_feed_ndcg(f, labels, ranks)[1]
    cached = pl.read_parquet(SID).sort("feed_id")
    np.testing.assert_array_equal(cached["feed_id"], data["feed_ids"][held])
    np.testing.assert_allclose(cached["r02"], base_ndcg, atol=1e-12, rtol=0)
    gate = (sizes[held] >= 51) & (sizes[held] <= 119)
    incumbent = np.where(gate, cached["deployment_behavioral"].to_numpy(), base_ndcg)

    def evaluate(priority):
        ordered = actual_slots.assign(np.where(zero, priority, ranks))
        actual_slots.verify(ordered)
        np.testing.assert_array_equal(ordered[~zero], ranks[~zero])
        return np.where(gate, incumbent, per_feed_ndcg(f, labels, ordered)[1])

    scores = {"sid": incumbent, "oracle": evaluate(ranks + (ranks.max() + 1) * labels)}
    for name, teacher in (("base", None), *models.items()):
        matrix = common
        if teacher is not None:
            teacher_scores = teacher.predict(teacher_input, num_threads=threads)
            teacher_rank = ordinal(feed, item, teacher_scores)
            matrix = np.column_stack((common, teacher_scores, (teacher_rank - 0.5) / sizes[row_groups])).astype(np.float32)
            scores[f"blend_{name}"] = evaluate(3 * ranks + teacher_rank[held_rows])
        sample = lgb.Dataset(matrix[fit_rows], np.zeros(int(fit_rows.sum()), dtype=np.float32))
        head = lgb.train(opts, sample, num_boost_round=32)
        scores[name] = evaluate(anchor[held_rows] + head.predict(matrix[held_rows], num_threads=threads))
        print("Randomized head", name, flush=True)

    comparisons = {
        "exact_vs_matched": ("exact", "matched"),
        "exact_vs_pool": ("exact", "pool"),
        "exact_vs_base": ("exact", "base"),
        "exact_vs_sid": ("exact", "sid"),
        "blend_exact_vs_blend_matched": ("blend_exact", "blend_matched"),
        "blend_exact_vs_blend_pool": ("blend_exact", "blend_pool"),
        "blend_exact_vs_sid": ("blend_exact", "sid"),
        "oracle_vs_sid": ("oracle", "sid"),
    }
    report = {}
    for wave, mask in (("early", times[held] <= TUNE_END), ("late", times[held] > TUNE_END)):
        ids = users[held][mask]
        report[wave] = {
            "feeds": int(mask.sum()), "ndcg": {k: float(v[mask].mean()) for k, v in scores.items()},
            "contrasts": {k: paired_bootstrap((scores[a] - scores[b])[mask], ids)
                          for k, (a, b) in comparisons.items()},
        }
    return {
        "fit_feeds": int(fit.sum()), "fit_same_category_pairs": len(positives),
        "held_rows": int(held_rows.sum()), "all_raw_numeric_rows_audited": len(frame), "validation": report,
    }


def run(manifest, r02, torch_python, threads):
    train, native, paths, checked = production(json.loads(manifest.read_text()))
    offsets = position_offsets(r02, torch_python)
    models, training, overlap = fit_teachers(train, offsets, threads)
    p_end = max(part["timestamp"].max() for part in native.values())
    return {
        "candidate_shards": paths, "shards_checked_from_raw": checked, "position_archive_sha256": REFERENCE_SHA,
        "position_bucket_upper_edges": list(BOUNDS), "position_offsets": offsets.tolist(), "training": training,
        "production_fit_max_timestamp": train["timestamp"].max(), "production_held_max_timestamp": p_end,
        "user_overlap_between_production_hold_waves": len(set(native["first"]["user_id"]) & set(native["second"]["user_id"])),
        "matched_share_same_as_exact": overlap, "native": native_score(models, native, offsets, threads),
        "randomized": randomized_transfer(models, r02, p_end, threads),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("/tmp/avito-hindsight-expanded-039/inventory.json"))
    parser.add_argument("--r02", type=Path, default=R02)
    parser.add_argument("--torch-python", type=Path, default=TORCH_PYTHON)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.manifest, args.r02, args.torch_python, args.threads)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

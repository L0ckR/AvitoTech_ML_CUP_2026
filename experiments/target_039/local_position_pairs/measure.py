"""Train and transfer position-matched same-slate candidate preferences."""

import argparse
import json
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parent / "new_signal")]

from category_slots import Slots, create_objective
from experiments.neural_fulltrain_20261117.compare import verify_official_labels
from experiments.target_039.early_slot_supervision.measure import (
    BASE, FEATURES, KEYS, PREPARED, paired_objective,
)
from experiments.target_039.new_signal.positive_regimes import (
    FIT_END, R02, TUNE_END, design, load_frame, ordinal, paired_bootstrap,
    per_feed_ndcg, score_frame,
)

DAY = 86400
SEED = 20261119
NEAR_ARMS = ("adjacent", "shuffled", "nonadjacent")
FIELDS = ("feed_id", "timestamp", "user_id", "category_id", "pos", "item_id", "target")
SID_CACHE = HERE.parents[2] / "solution/sid-next-item-20261118/per_feed.parquet"
RAW_VAL = Path("/tmp/avito-model-plan/real_val")
FIT_END_P = 20712
HELD_DAYS = {"first": (20713, 20714), "second": (20715, 20715)}


def pair_shard(path, randomized_users, raw_path):
    frame = pl.read_parquet(path, columns=list(dict.fromkeys((*FIELDS, *FEATURES))))
    if raw_path:
        lists = ("category_id", "pos", "item_id", "target")
        order = ("feed_id", "pos", "item_id")
        official = pl.read_parquet(raw_path, columns=list(FIELDS)).explode(lists)
        observed = frame.select(pl.col(FIELDS).cast(pl.Int64)).sort(order)
        expected = official.select(pl.col(FIELDS).cast(pl.Int64)).sort(order)
        if not observed.equals(expected):
            raise ValueError(f"Candidate identities, positions or labels differ from the source for {path.name}")
    frame = frame.filter((pl.col("user_id") > 0) & ~pl.col("user_id").is_in(randomized_users.implode()))
    frame = frame.with_columns(
        pl.col("pos").max().over("feed_id").alias("end"),
        (pl.col("timestamp") // DAY).alias("day"),
        (pl.col("pos").n_unique().over("feed_id") == pl.len().over("feed_id")).alias("unique_pos"),
        pl.col("target").max().over("feed_id", "item_id").alias("max_item_target"),
    )
    frame = frame.filter(pl.col("unique_pos") & ((pl.col("end") - pl.col("pos")) >= 4))
    frame = frame.with_columns(pl.when(pl.col("target") == 1).then(pl.col("pos")).max().over("feed_id").alias("anchor"))
    frame = frame.filter(
        (pl.col("pos") < pl.col("anchor")) & (pl.col("item_id") > 0) & (pl.col("category_id") > 0)
    ).with_row_index("row")
    positions = ("feed_id", "category_id")
    positive = frame.filter(pl.col("target") == 1).select(
        *positions, "day", "user_id", "pos",
        pl.col("item_id").alias("positive_id"), pl.col("row").alias("positive"),
        (pl.col("pos") // 16).alias("slot"),
        (pl.col("pos") % 2 == 0).alias("pos_before_neg"),
        pl.when(pl.col("pos") % 2 == 0).then(pl.col("pos") + 1).otherwise(pl.col("pos") - 1).alias("buddy_pos"),
    )
    negative = frame.filter(pl.col("max_item_target") == 0).select(*positions, "item_id", "pos", "row")
    adjacent = positive.join(
        negative.rename({"pos": "buddy_pos", "row": "adjacent", "item_id": "adjacent_id"}),
        on=[*positions, "buddy_pos"], validate="1:1",
    ).filter(pl.col("positive_id") != pl.col("adjacent_id"))
    nonadjacent = adjacent.join(
        negative.rename({"pos": "other_pos", "row": "nonadjacent", "item_id": "nonadjacent_id"}),
        on=list(positions),
    ).filter(
        ((pl.col("other_pos") // 16) == pl.col("slot"))
        & ((pl.col("other_pos") - pl.col("pos")).abs() >= 4)
        & ((pl.col("other_pos") > pl.col("pos")) == pl.col("pos_before_neg"))
        & (pl.col("positive_id") != pl.col("nonadjacent_id"))
        & (pl.col("adjacent_id") != pl.col("nonadjacent_id"))
    ).sort(
        "positive", pl.col("other_pos").hash(seed=SEED), "other_pos"
    ).unique("positive", keep="first", maintain_order=True)
    if (
        (nonadjacent["other_pos"] // 16 != nonadjacent["buddy_pos"] // 16).any()
        or nonadjacent["positive"].n_unique() != len(nonadjacent)
    ):
        raise ValueError("Near and far supervision must have identical positive-side and slot support")
    values = frame.select(FEATURES).to_numpy(order="c").astype(np.float32)
    paired = np.stack([values[nonadjacent[c].to_numpy()] for c in ("positive", "adjacent", "nonadjacent")], axis=1)
    return nonadjacent.select("feed_id", "category_id", "day", "user_id", "slot", "pos_before_neg"), paired, len(adjacent)


def cohorts(paths, official):
    known_r = pl.scan_parquet(sorted((PREPARED / "val").glob("*.parquet"))).select("user_id").unique().collect()["user_id"]
    known_r = known_r.filter(known_r > 0)
    data = [pair_shard(path, known_r, official.get(path.name, {}).get("path")) for path in paths]
    meta = pl.concat([m for m, _, _ in data]).with_row_index("row")
    vectors = np.concatenate([x for _, x, _ in data])
    meta = meta.with_columns((pl.col("user_id").hash(seed=SEED) % 5 == 0).alias("held_user"))
    candidates = {
        "fit": meta.filter((pl.col("day") < FIT_END_P) & ~pl.col("held_user")),
        **{
            name: meta.filter(pl.col("day").is_between(start, last) & pl.col("held_user"))
            for name, (start, last) in HELD_DAYS.items()
        },
    }
    rng = np.random.default_rng(SEED)
    subsets = {}
    for k, frame in candidates.items():
        by_slot = frame.sort("day", "category_id", "slot", "row").partition_by("day", "category_id", "slot")
        balanced = []
        shuffled = []
        for group in by_slot:
            row = group["row"].to_numpy()
            side = group["pos_before_neg"].to_numpy()
            n = min(int(side.sum()), int((~side).sum()))
            if n:
                balanced.append(np.r_[rng.permutation(row[~side])[:n], rng.permutation(row[side])[:n]])
                shuffled.append(rng.permutation(np.arange(2 * n)) < n)
        if not balanced:
            raise ValueError(f"Empty position-matched {k} set")
        take = np.concatenate(balanced)
        labels = meta["pos_before_neg"].to_numpy()[take]
        null_labels = np.concatenate(shuffled)
        if labels.sum() * 2 != len(labels) or null_labels.sum() != labels.sum():
            raise ValueError("Positive and negative position counts must match")
        subsets[k] = {
            "values": vectors[take],
            "side": labels,
            "shuffled_side": null_labels,
            "meta": meta[take],
            "eligible_pairs_before_side_balance": len(frame),
        }
    fit_u = set(subsets["fit"]["meta"]["user_id"])
    if any(fit_u & set(subsets[name]["meta"]["user_id"]) for name in HELD_DAYS):
        raise ValueError("Production fit and held users overlap")
    if fit_u & set(known_r):
        raise ValueError("Production fit includes an evaluation user")
    shared_hold_users = set(subsets["first"]["meta"]["user_id"]) & set(subsets["second"]["meta"]["user_id"])
    return subsets, {
        "original_adjacent_pairs": sum(n for _, _, n in data),
        "adjacent_with_matched_nonadjacent": len(meta),
        "users_shared_between_production_hold_waves": len(shared_hold_users),
    }


def train_teacher(subsets, threads):
    fit = subsets["fit"]
    near, far, side = fit["values"][:, :2], fit["values"][:, [0, 2]], fit["side"]
    # Store pairs true-positive first. Flipping the side in the randomized
    # control swaps which original row receives the positive objective value.
    shuffled = near.copy()
    swap = side != fit["shuffled_side"]
    shuffled[swap] = shuffled[swap, ::-1]
    if np.all(swap) or not np.any(swap):
        raise ValueError("Degenerate shuffle control")
    params = dict(
        BASE, objective=paired_objective, num_leaves=31, min_data_in_leaf=128,
        learning_rate=0.05, lambda_l2=5.0, num_threads=threads,
    )
    models = {}
    for name, arm in zip(NEAR_ARMS, (near, shuffled, far)):
        rows = arm.reshape(-1, len(FEATURES))
        dataset = lgb.Dataset(rows, np.zeros(len(rows), dtype=np.float32), categorical_feature=[0])
        models[name] = lgb.train(params, dataset, num_boost_round=96)
    metrics = {}
    for key in HELD_DAYS:
        held = subsets[key]
        locations = {
            "adjacent": held["values"][:, :2],
            "nonadjacent": held["values"][:, [0, 2]],
        }
        metrics[key] = {}
        for target, pairs in locations.items():
            loss = {}
            metrics[key][target] = {}
            for arm, model in models.items():
                predicted = model.predict(pairs.reshape(-1, len(FEATURES)), num_threads=threads).reshape(-1, 2)
                margin = predicted[:, 0] - predicted[:, 1]
                loss[arm] = np.logaddexp(0, -margin)
                metrics[key][target][arm] = {
                    "logloss": float(loss[arm].mean()),
                    "accuracy": float(((margin > 0) + 0.5 * (margin == 0)).mean()),
                }
            for control in ("shuffled", "nonadjacent"):
                effect = paired_bootstrap(loss["adjacent"] - loss[control], held["meta"]["user_id"].to_numpy())
                metrics[key][target][f"adjacent_minus_{control}"] = {
                    "delta_logloss": effect["delta_ndcg"],
                    "ci95": effect["ci95"],
                }
    print("Paired production", json.dumps(metrics), flush=True)
    return models, metrics, {"shuffled_fraction": float(swap.mean())}


def readout(models, threads):
    frame, raw = load_frame()
    official = pl.read_parquet(sorted((PREPARED / "val").glob("*.parquet")), columns=[*KEYS, *FEATURES]).sort(KEYS)
    if not frame.select(KEYS).equals(official.select(KEYS)):
        raise ValueError("Prepared teacher features and expected R keys differ")
    view = design(frame, raw)
    feed, item = view["keys"]
    y, anchor, groups, times, users = (view[k] for k in ("candidate_labels", "anchor", "groups", "times", "users"))
    known_r_hold = users[(times > FIT_END) & (users > 0)]
    hold_feeds = times > FIT_END
    fit_feeds = (times <= FIT_END) & ~np.isin(users, known_r_hold)
    fit, hold = fit_feeds[view["row_group"]], hold_feeds[view["row_group"]]
    if (int(fit_feeds.sum()), int(hold_feeds.sum()), int(hold.sum())) != (7533, 6880, 662210):
        raise ValueError("Unexpected R split sizes")
    held_frame = frame.filter(hold)
    verify_official_labels(held_frame.with_columns(pl.col(KEYS).cast(pl.Int64)), RAW_VAL)
    reference = score_frame(R02 / "ensemble-validation.parquet", held_frame).to_numpy()
    np.testing.assert_array_equal(reference, view["exact_r02"][hold])
    _, base_ndcg = per_feed_ndcg(feed[hold], y[hold], reference)
    cached = pl.read_parquet(SID_CACHE).sort("feed_id")
    np.testing.assert_array_equal(cached["feed_id"], view["feed_ids"][hold_feeds])
    np.testing.assert_allclose(cached["r02"], base_ndcg, atol=1e-12, rtol=0)
    active = (groups[hold_feeds] >= 51) & (groups[hold_feeds] <= 119)
    incumbent = np.where(active, cached["deployment_behavioral"].to_numpy(), base_ndcg)

    category = frame["category_id"].to_numpy()
    fit_slots = Slots(feed[fit], item[fit], category[fit], view["exact_r02"][fit])
    hold_slots = Slots(feed[hold], item[hold], category[hold], reference)
    fit_group = np.repeat(np.arange(fit_feeds.sum()), groups[fit_feeds])
    positive, negative, n_category = fit_slots.comparisons(y[fit])
    held_positive, held_negative, held_category = hold_slots.comparisons(y[hold])
    head_objective = create_objective(
        fit_slots, positive, negative, fit_group, groups[fit_feeds], view["idcg"][fit_feeds], anchor[fit], "uniform_pairs",
    )
    inputs = official.select(FEATURES).to_numpy(order="c")
    common = np.column_stack((view["matrix"], inputs)).astype(np.float32)
    params = dict(
        BASE, objective=head_objective, num_leaves=15, min_data_in_leaf=256,
        learning_rate=0.035, lambda_l2=6., num_threads=threads,
    )
    metrics = {"r02": base_ndcg, "sid": incumbent}
    improvements = {}
    pair_losses = {}
    priorities = {}
    for name, teacher in (("common", None), *models.items()):
        if teacher is None:
            matrix = common
        else:
            teacher_scores = teacher.predict(inputs, num_threads=threads)
            rank = (ordinal(feed, item, teacher_scores) - 0.5) / groups[view["row_group"]]
            matrix = np.column_stack((common, teacher_scores, rank)).astype(np.float32)
        model = lgb.train(params, lgb.Dataset(matrix[fit], np.zeros(int(fit.sum()), dtype=np.float32)), num_boost_round=32)
        priority = anchor[hold] + model.predict(matrix[hold], num_threads=threads)
        priorities[name] = priority
        order = hold_slots.assign(priority)
        hold_slots.verify(order)
        _, quality = per_feed_ndcg(feed[hold], y[hold], order)
        metrics[name] = quality
        metrics[f"{name}_sid"] = np.where(active, incumbent, quality)
        pair_losses[name] = np.logaddexp(0, -(priority[held_positive] - priority[held_negative]))
        print("Randomized readout", name, flush=True)

    comparisons = {
        "adjacent_vs_common": ("adjacent", "common"),
        "adjacent_vs_shuffled": ("adjacent", "shuffled"),
        "adjacent_vs_nonadjacent": ("adjacent", "nonadjacent"),
        "adjacent_vs_r02": ("adjacent", "r02"),
        "adjacent_preserve_sid_vs_sid": ("adjacent_sid", "sid"),
        "adjacent_preserve_sid_vs_shuffled": ("adjacent_sid", "shuffled_sid"),
        "adjacent_preserve_sid_vs_nonadjacent": ("adjacent_sid", "nonadjacent_sid"),
    }
    held_groups = view["row_group"][hold]
    discount = 1.0 / np.log2(groups[held_groups] - reference + 2)
    pair_weight = np.abs(discount[held_positive] - discount[held_negative]) / view["idcg"][held_groups[held_positive]]
    baseline_wrong = reference[held_positive] < reference[held_negative]
    pair_tune = held_frame["timestamp"].to_numpy()[held_positive] <= TUNE_END
    for wave, mask in (("early", times[hold_feeds] <= TUNE_END), ("late", times[hold_feeds] > TUNE_END)):
        held_users = users[hold_feeds][mask]
        pair_wave = pair_tune if wave == "early" else ~pair_tune
        wrong = baseline_wrong & pair_wave
        improve = {
            name: float(np.average((p[held_positive] > p[held_negative])[wrong], weights=pair_weight[wrong]))
            for name, p in priorities.items()
        }
        improvements[wave] = {
            "feeds": int(mask.sum()), "same_category_pairs": int(pair_wave.sum()),
            "ndcg": {name: float(v[mask].mean()) for name, v in metrics.items()},
            "ndcg_contrasts": {
                key: paired_bootstrap((metrics[a] - metrics[b])[mask], held_users)
                for key, (a, b) in comparisons.items()
            },
            "pair_losses": {key: float(values[pair_wave].mean()) for key, values in pair_losses.items()},
            "discount_weighted_fraction_of_baseline_wrong_pairs_reversed": improve,
        }
    return {"fit_feeds": int(fit_feeds.sum()), "fit_pairs": len(positive), "fit_categories_with_pairs": n_category,
            "held_categories_with_pairs": held_category, "held_rows": int(hold.sum()), "validation": improvements}


def run(manifest, output, threads):
    official = json.loads(manifest.read_text())
    paths = sorted((PREPARED / "train").glob("*.parquet"))
    if len(paths) != 64:
        raise ValueError("Expected the same 64 prepared shards as the matched exact-position baseline")
    subsets, coverage = cohorts(paths, official)
    counts = {
        name: {
            "pairs": len(value["side"]), "positive_at_earlier_position": int(value["side"].sum()),
            "feeds": value["meta"]["feed_id"].n_unique(), "users": value["meta"]["user_id"].n_unique(),
            "unbalanced_pairs": value["eligible_pairs_before_side_balance"],
            "start_day": value["meta"]["day"].min(), "end_day": value["meta"]["day"].max(),
        }
        for name, value in subsets.items()
    }
    print(json.dumps({"prepared_shards": len(paths), "coverage": coverage, "cohorts": counts}), flush=True)
    model, metrics, checks = train_teacher(subsets, threads)
    result = {
        "prepared_shards": [path.name for path in paths],
        "shards_rechecked_from_raw": [path.name for path in paths if path.name in official],
        "raw_manifest": str(manifest), "coverage": coverage,
        "cohorts": counts, "production_metrics": metrics, "balance_checks": checks,
        "randomized_transfer": readout(model, threads),
    }
    output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("/tmp/avito-hindsight-expanded-039/inventory.json"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    run(args.manifest, args.output, args.threads)

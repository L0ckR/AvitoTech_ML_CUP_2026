"""Transfer same-user earlier choice pairs with unpaired and matched-user controls."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parent / "new_signal")]

from category_slots import Slots, create_objective
from experiments.neural_fulltrain_20261117.compare import digest
from experiments.target_039.f2_zero_specialist.measure import SID
from experiments.target_039.new_signal.positive_regimes import (
    FIT_END, R02, TUNE_END, design, load_frame, ordinal, paired_bootstrap, per_feed_ndcg, score_frame,
)

PRIOR = Path("/tmp/avito-fulltrain/target-039-results/returning-039/prior-feeds.parquet")
PRIOR_SHA = "e234690f4dff22e23968d59aded6e9c527010b6a77ebac39656c69a00d5a8b07"
OLD_STORE = Path("/tmp/avito-ml-cup-2026/neural-raw/train/item_embeddings")
VAL = Path("/tmp/avito-model-plan/real_val")
SEED = 666
MIN_SIM = 0.70
MAX_PAIRS_PER_PROFILE = 512
KEYS = ("feed_id", "item_id")
PROFILE = ("user_id", "category_id")


def embedding_store(root):
    meta = json.loads((root / "data.meta").read_text())
    if meta["dtype"] != "int8" or meta["shape"][1] != 128:
        raise ValueError(f"Unexpected official vectors at {root}")
    return np.memmap(root / "data.memmap", dtype=np.int8, mode="r", shape=tuple(meta["shape"]))


def normalize(x):
    x = x.astype(np.float32)
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1e-8)


def production(prior, raw, vectors):
    if digest(prior) != PRIOR_SHA:
        raise ValueError("Expected the complete verified 512-shard returning-user archive")
    columns = ("item_id", "category_id", "target", "pos", "item_id__embedding_idx")
    original = pl.read_parquet(prior)
    if len(original) != 20374 or original["timestamp"].max() >= raw["timestamp"].min():
        raise ValueError("Old choice events must precede every randomized feed")
    items = original.explode(columns).with_columns(pl.col("pos").max().over("feed_id").alias("end"))
    items = items.filter(
        (pl.col("item_id") > 0) & (pl.col("category_id") > 0) & (pl.col("item_id__embedding_idx") >= 0)
        & ((pl.col("end") - pl.col("pos")) >= 4)
    ).with_columns(pl.when(pl.col("target") == 1).then(pl.col("pos")).max().over("feed_id").alias("anchor"))
    groups = (
        items.filter(pl.col("pos") < pl.col("anchor")).sort("feed_id", "category_id", "pos", "item_id")
        .group_by("user_id", "category_id", "timestamp", "feed_id", maintain_order=True)
        .agg("target", "item_id__embedding_idx", "item_id")
        .filter(pl.col("target").list.sum().is_between(1, pl.col("target").list.len() - 1))
        .sort("user_id", "category_id", "timestamp", "feed_id")
    )
    source = defaultdict(list)
    for user, cat, time, _, y, index, ids in groups.iter_rows():
        y, index, ids = (np.asarray(a) for a in (y, index, ids))
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        a, b = np.nonzero(ids[pos, None] != ids[neg])
        choices = np.column_stack((index[pos[a]], index[neg[b]], np.full(len(a), time)))
        if len(choices):
            source[user, cat].append(choices)
    num_pairs = sum(sum(map(len, groups)) for groups in source.values())
    memory = {}
    rng = np.random.default_rng(SEED)
    for key, blocks in sorted(source.items()):
        choice = np.concatenate(blocks)
        if len(choice) > MAX_PAIRS_PER_PROFILE:
            choice = choice[np.sort(rng.choice(len(choice), MAX_PAIRS_PER_PROFILE, replace=False))]
        a, b = (normalize(vectors[choice[:, j]]) for j in (0, 1))
        valid = a.any(axis=1) & b.any(axis=1)
        if valid.any():
            memory[key] = (a[valid], b[valid], float(choice[valid, 2].mean()))
    return memory, {
        "archived_feeds": len(original), "archived_users": original["user_id"].n_unique(),
        "latest_production_timestamp": original["timestamp"].max(),
        "old_mixed_category_lists": len(groups), "old_distinct_item_pairs": num_pairs,
        "effective_pairs": sum(len(a) for a, _, _ in memory.values()), "user_category_memories": len(memory),
    }


def donor_mapping(memory):
    by_category = defaultdict(list)
    for key in memory:
        by_category[key[1]].append(key)
    pairs, diagnostics = {}, defaultdict(list)
    for pool in by_category.values():
        if len(pool) < 2:
            continue
        matrix = normalize(np.stack([(memory[key][0] + memory[key][1]).mean(axis=0) for key in pool]))
        sizes = np.log1p([len(memory[key][0]) for key in pool])
        ages = np.array([memory[key][2] for key in pool]) / 86400
        for index, key in enumerate(pool):
            cos = matrix @ matrix[index]
            size_gap = np.abs(sizes - sizes[index])
            age_gap = np.abs(ages - ages[index])
            distance = 3 * (1 - cos) + size_gap + age_gap / 3
            distance[index] = np.inf
            chosen = int(np.argmin(distance))
            pairs[key] = pool[chosen]
            diagnostics["centroid_cosine"].append(float(cos[chosen]))
            diagnostics["pair_count_log_gap"].append(float(size_gap[chosen]))
            diagnostics["mean_time_gap_days"].append(float(age_gap[chosen]))
    return pairs, {key: float(np.median(value)) for key, value in diagnostics.items()}


def episode_features(x, memory):
    a, b, _ = memory
    pos, neg = x @ a.T, x @ b.T
    mp, mn = pos.max(axis=1), neg.max(axis=1)
    output = np.column_stack((mp, mn, (pos - neg).mean(axis=1), np.zeros((len(x), 3))))
    first, second = np.triu_indices(len(x), 1)
    numerator = np.zeros((2, len(x)))
    denominator = np.zeros((2, len(x)))
    for start in range(0, len(first), 512):
        i, j = first[start:start + 512], second[start:start + 512]
        direct = np.minimum(pos[i], neg[j]).max(axis=1)
        cross = np.minimum(neg[i], pos[j]).max(axis=1)
        free_direct = np.minimum(mp[i], mn[j])
        free_cross = np.minimum(mn[i], mp[j])
        for k, (p, q) in enumerate(((direct, cross), (free_direct, free_cross))):
            weight = (np.maximum(p, q) - MIN_SIM).clip(min=0)
            margin = weight * (p - q)
            numerator[k] += (
                np.bincount(i, weights=margin, minlength=len(x)) - np.bincount(j, weights=margin, minlength=len(x))
            )
            denominator[k] += np.bincount(i, weights=weight, minlength=len(x)) + np.bincount(j, weights=weight, minlength=len(x))
    board = numerator / denominator.clip(min=1e-12)
    output[:, 3] = board[1]  # Similar past preferences whose two sides need not co-occur.
    output[:, 4] = board[0] - board[1]
    output[:, 5] = board[0]
    return output


def build_features(raw, memory, donors, vectors):
    x = np.zeros((len(raw), 8), dtype=np.float32)
    support = np.zeros(len(raw), dtype=bool)
    paired = np.zeros(len(raw), dtype=bool)
    keys = pl.DataFrame(list(memory), schema=[(key, raw.schema[key]) for key in PROFILE], orient="row")
    eligible = raw.with_row_index("row").filter(pl.col("item_id__embedding_idx") >= 0).join(
        keys, on=list(PROFILE), how="semi", maintain_order="left",
    )
    for section in eligible.partition_by("feed_id", "category_id", maintain_order=True):
        key = tuple(section.select(PROFILE).row(0))
        indices = section["row"].to_numpy()
        support[indices] = True
        if key not in donors or len(section) < 2:
            continue
        current = normalize(vectors[section["item_id__embedding_idx"].to_numpy()])
        valid = current.any(axis=1)
        if valid.sum() < 2:
            continue
        rows = indices[valid]
        x[rows, :6] = episode_features(current[valid], memory[key])
        other = episode_features(current[valid], memory[donors[key]])
        x[rows, 6] = other[:, 4]
        x[rows, 7] = other[:, 5]
        paired[rows] = True
    return x, support, paired


def randomized_rows():
    lists = ("item_id", "target", "category_id", "item_id__embedding_idx")
    return (
        pl.scan_parquet(sorted((VAL / "impressions").glob("*.parquet"))).select(
            "feed_id", "timestamp", "user_id", *lists,
        ).explode(lists).sort(KEYS).collect()
    )


def evaluate(raw, x, any_support, available, threads):
    frame, forecast = load_frame()
    fields = (*KEYS, "user_id", "timestamp", "category_id", "target")
    if not raw.select(fields).equals(frame.select(fields)):
        raise ValueError("Official keys and labels differ from the OOF input")
    data = design(frame, forecast)
    y, anchor, base, group, sizes, times, users, cats = (
        *(data[name] for name in ("candidate_labels", "anchor", "exact_r02", "row_group", "groups", "times", "users")),
        raw["category_id"].to_numpy().astype(np.int16),
    )
    feed, item = data["keys"]
    held = times > FIT_END
    fit = ~held & ~np.isin(users, users[held & (users > 0)])
    held_rows, fit_rows = held[group], fit[group]
    if (int(fit.sum()), int(held.sum()), int(held_rows.sum())) != (7533, 6880, 662210):
        raise ValueError("Unexpected held rows or user-excluded fit cohort")
    np.testing.assert_array_equal(base[held_rows], score_frame(R02 / "ensemble-validation.parquet", frame.filter(held_rows)))
    supported_fit = fit_rows & available
    fit_slots = Slots(feed[supported_fit], item[supported_fit], cats[supported_fit], base[supported_fit])
    positive, negative, groups_fit = fit_slots.comparisons(y[supported_fit])
    objective = create_objective(
        fit_slots, positive, negative, group[supported_fit], sizes, data["idcg"], anchor[supported_fit], "uniform_pairs",
    )
    f, i, labels, ranks = (v[held_rows] for v in (feed, item, y, base))
    h = available[held_rows]
    held_slots = Slots(f, i, np.where(h, cats[held_rows] + 1, 0), ranks)
    r02_ndcg = per_feed_ndcg(f, labels, ranks)[1]
    sid_frame = pl.read_parquet(SID).sort("feed_id")
    np.testing.assert_array_equal(sid_frame["feed_id"], data["feed_ids"][held])
    np.testing.assert_allclose(sid_frame["r02"], r02_ndcg, rtol=0, atol=1e-12)
    gate = (sizes[held] >= 51) & (sizes[held] <= 119)
    sid = np.where(gate, sid_frame["deployment_behavioral"].to_numpy(), r02_ndcg)

    def ndcg(priority):
        new = held_slots.assign(np.where(h, priority, ranks))
        held_slots.verify(new)
        np.testing.assert_array_equal(new[~h], ranks[~h])
        return np.where(gate, sid, per_feed_ndcg(f, labels, new)[1])

    # Shared direct controls include the OOF user history and independently
    # matched past winners/losers before adding the exact or donor contrast.
    common = np.column_stack((data["matrix"], x[:, :4])).astype(np.float32)
    params = dict(num_threads=threads, deterministic=True, force_col_wise=True, seed=SEED, verbosity=-1,
                  objective=objective, min_data_in_leaf=32, learning_rate=0.035, num_leaves=7, lambda_l2=8.)
    forecasts = {"sid": sid, "oracle": ndcg(ranks + (ranks.max() + 1) * labels)}
    readout, reference_extra = {}, None
    for name, col in (("history_and_unpaired", None), ("own", 4), ("donor", 6)):
        features = common if col is None else np.column_stack((common, x[:, col])).astype(np.float32)
        model = lgb.train(params, lgb.Dataset(features[supported_fit], np.zeros(int(supported_fit.sum()), dtype=np.float32)),
                          num_boost_round=32)
        extra = np.zeros(len(f))
        extra[h] = model.predict(features[held_rows & available], num_threads=threads)
        forecasts[name] = ndcg(anchor[held_rows] + extra)
        if reference_extra is None:
            reference_extra = extra
        counts = model.feature_importance(importance_type="split")
        readout[name] = {
            "total_tree_splits": int(counts.sum()),
            "episodic_feature_splits": None if col is None else int(counts[-1]),
            "holdout_scores_different_from_control": int(np.count_nonzero(extra != reference_extra)),
        }
    for name, col in (("unpaired", 3), ("own", 5), ("donor", 7)):
        forecasts[f"blend_{name}"] = ndcg(3 * ranks + ordinal(f, i, x[held_rows, col]))
    for name in forecasts:
        if not np.isfinite(forecasts[name]).all():
            raise ValueError(f"Nonfinite NDCG for {name}")
    supported_pairs = np.bincount(group[available], minlength=len(times)) > 0
    has_prior = np.bincount(group[any_support], minlength=len(times)) > 0
    endpoints = {
        "own_vs_history_and_unpaired": ("own", "history_and_unpaired"), "own_vs_donor": ("own", "donor"),
        "own_vs_sid": ("own", "sid"), "blend_own_vs_blend_unpaired": ("blend_own", "blend_unpaired"),
        "blend_own_vs_blend_donor": ("blend_own", "blend_donor"), "blend_own_vs_sid": ("blend_own", "sid"),
        "oracle_vs_sid": ("oracle", "sid"),
    }
    validation = {}
    for wave, mask in (("early", times[held] <= TUNE_END), ("late", times[held] > TUNE_END)):
        supported = supported_pairs[held] & mask
        fits = {"all": mask, "matched_support": supported}
        validation[wave] = {
            "feeds": int(mask.sum()), "feeds_with_own_history_choice": int((has_prior[held] & mask).sum()),
            "modifiable_category_feeds_before_sid_gate": int(supported.sum()),
            "modifiable_category_feeds_after_sid_gate": int((supported & ~gate).sum()),
            "ndcg": {name: float(score[mask].mean()) for name, score in forecasts.items()},
        }
        for scope, rows in fits.items():
            validation[wave][scope] = {
                name: paired_bootstrap((forecasts[a] - forecasts[b])[rows], users[held][rows])
                for name, (a, b) in endpoints.items()
            }
    return {"fit_total_feeds": int(fit.sum()), "fit_supported_candidate_rows": int(supported_fit.sum()),
            "fit_supported_mixed_category_groups": groups_fit, "fit_supported_pairs": len(positive),
            "held_candidate_rows": int(held_rows.sum()), "readout": readout, "validation": validation}


def run(prior, threads):
    raw = randomized_rows()
    memory, coverage = production(prior, raw, embedding_store(OLD_STORE))
    donors, donor_audit = donor_mapping(memory)
    x, support, pairs = build_features(raw, memory, donors, embedding_store(VAL))
    return {
        "source_sha256": PRIOR_SHA, "production": coverage, "matched_donors": donor_audit,
        "min_joint_similarity": MIN_SIM, "max_pairs_per_user_category": MAX_PAIRS_PER_PROFILE,
        "randomized": evaluate(raw, x, support, pairs, threads),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, default=PRIOR)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.prior, args.threads), indent=2, allow_nan=False) + "\n")

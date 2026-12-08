"""Estimate candidate-level action profiles from earlier users' recorded histories."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import ordinal, paired_bootstrap, per_feed_ndcg, verify_official_labels
from experiments.target_039.new_signal.positive_regimes import design, load_frame
from experiments.target_039.production_policy_distillation.measure import COMMON
from experiments.target_039.retrieval.measure import FIT_END, R02, TUNE_END, VAL
from experiments.target_039.strong_supervision.measure import objective

MANIFEST = Path("/tmp/avito-hindsight-expanded-039/inventory.json")
FULL = Path("/tmp/avito-fulltrain/target-039-results/full-item-039-bundle/item-aggregates.parquet")
LEGACY = Path("solution/item_priors.parquet")
SID = Path("solution/sid-next-item-20261118/per_feed.parquet")
PIVOT = 1789603200  # 17 September 2026 UTC
SEED = 20261119
PRIOR_STRENGTH = 8.0
HIST = ("history__item_id", "history__event_type", "history__event_source")
TYPE, SOURCE = HIST[1:]
FLAGS = ("all_type", "all_source", "fit_type", "fit_source", "held_type", "held_source")
KEYS = ("feed_id", "item_id")


def read_population(paths, candidate_ids, blocked_users, first_randomized):
    parts = []
    for path in paths:
        files = pl.scan_parquet(path)
        if files.select(pl.col("timestamp").max()).collect().item() >= first_randomized:
            raise ValueError(f"Production history does not precede randomized showing: {path}")
        eligible = files.filter((pl.col("user_id") > 0) & ~pl.col("user_id").is_in(blocked_users))
        rows = (eligible.select("user_id", "timestamp", *HIST).explode(*HIST)
                .rename({HIST[0]: "item_id"}).filter(pl.col("item_id").is_in(candidate_ids))
                .with_columns((pl.col("user_id").hash(seed=SEED) % 4 == 0).alias("is_held_user")))
        earlier = (pl.col("timestamp") < PIVOT) & ~pl.col("is_held_user")
        later = (pl.col("timestamp") >= PIVOT) & pl.col("is_held_user")
        raw_type = pl.lit(2, dtype=pl.UInt32).pow(pl.col(TYPE).cast(pl.UInt32))
        raw_source = pl.lit(2, dtype=pl.UInt32).pow(pl.col(SOURCE).cast(pl.UInt32))
        observed = (rows.with_columns(raw_type.alias("all_type"), raw_source.alias("all_source"),
                                     pl.when(earlier).then(raw_type).otherwise(0).alias("fit_type"),
                                     pl.when(earlier).then(raw_source).otherwise(0).alias("fit_source"),
                                     pl.when(later).then(raw_type).otherwise(0).alias("held_type"),
                                     pl.when(later).then(raw_source).otherwise(0).alias("held_source"))
                    .group_by("item_id", "user_id").agg(pl.col(*FLAGS).bitwise_or()).collect())
        parts.append(observed)
    result = (pl.concat(parts).group_by("item_id", "user_id").agg(pl.col(*FLAGS).bitwise_or())
              .sort("item_id", "user_id"))
    if not len(result) or result.filter((pl.col("fit_type") > 0) & (pl.col("held_type") > 0)).height:
        raise ValueError("Missing population or a user occurs in both history witness sets")
    return result


def item_counts(members):
    ids, starts = np.unique(members["item_id"].to_numpy(), return_index=True)
    output = {}
    for split in ("all", "fit", "held"):
        actions = members[f"{split}_type"].to_numpy()
        sources = members[f"{split}_source"].to_numpy()
        if np.any((actions > 0) != (sources > 0)) or actions.max() >= 2**11 or sources.max() >= 2**31:
            raise ValueError("Unexpected type or source bit masks")
        users = np.add.reduceat(actions > 0, starts)
        counts = np.column_stack([np.add.reduceat((column & (1 << code)) != 0, starts)
                                  for column, width in ((actions, 11), (sources, 31)) for code in range(width)])
        if np.any(counts > users[:, None]):
            raise ValueError("Distinct type counts exceed the audience size")
        output[split] = (users, counts)
    return ids, output


def buckets(categories, users, views):
    widths = np.searchsorted([1, 2, 4, 8, 16, 32], users, side="left")
    exposures = np.searchsorted([0, 2, 7, 31, 127], views, side="left")
    return (categories.astype(np.int64) * 8 + widths) * 6 + exposures


def estimates(users, count, category):
    groups = category.astype(np.int64)
    n = np.bincount(groups, weights=users, minlength=64)
    denom = n[:, None] + 128
    p = np.column_stack([np.bincount(groups, weights=column, minlength=64) for column in count.T])
    entire = (count.sum(axis=0) + 0.5) / (users.sum() + 1.)
    coarse = ((p + 128 * entire) / denom)[groups]
    actual = (count + PRIOR_STRENGTH * coarse) / (users[:, None] + PRIOR_STRENGTH)
    return coarse.clip(1e-6, 1-1e-6), actual.clip(1e-6, 1-1e-6)


def shuffled_index(group, keep):
    rng = np.random.default_rng(SEED)
    keys = np.flatnonzero(keep)
    keys = keys[np.argsort(group[keys], kind="stable")]
    boundaries = np.r_[0, np.flatnonzero(np.diff(group[keys])) + 1, len(keys)]
    lookup = np.arange(len(group))
    for a, b in zip(boundaries[:-1], boundaries[1:], strict=True):
        if b - a > 1:
            draw = rng.permutation(keys[a:b])
            lookup[draw] = np.roll(draw, 1)
    return lookup


def witness(records, categories, members, ids):
    fit_users, fit = records["fit"]
    held_users, held = records["held"]
    coarse, actual = estimates(fit_users, fit, categories)
    lookup = shuffled_index(buckets(categories, fit_users, np.zeros_like(fit_users)), fit_users >= 2)
    active = (fit_users >= 2) & (held_users > 0) & (lookup != np.arange(len(lookup)))
    supporters = np.flatnonzero(fit.sum(axis=0) >= 200)
    item_rows = np.searchsorted(ids, members["item_id"].to_numpy())
    supported = active[item_rows] & (members["held_type"].to_numpy() > 0)
    item_rows = item_rows[supported]
    user_units, user_codes = np.unique(members["user_id"].to_numpy()[supported], return_inverse=True)
    item_units, item_codes = np.unique(item_rows, return_inverse=True)
    if len(item_rows) != int(held_users[active].sum()) or len(item_units) != active.sum():
        raise ValueError("Held records and item counts disagree")
    placebo = coarse + (actual - coarse)[lookup]
    evidence = {}
    for label, codes, flag in (("types", supporters[supporters < 11], "held_type"),
                               ("sources", supporters[supporters >= 11], "held_source")):
        if not len(codes) or active.sum() < 100:
            raise ValueError("Insufficient held action-profile support")
        group_codes = codes if label == "types" else codes - 11
        bitmap = members[flag].to_numpy()[supported].astype(np.int64)
        outcomes = (bitmap[:, None] & (1 << group_codes)) != 0
        losses = {}
        for name, prob in (("base", coarse), ("typed", actual), ("shuffled", placebo)):
            p = prob[item_rows][:, codes].clip(1e-6, 1-1e-6)
            losses[name] = -np.where(outcomes, np.log(p), np.log1p(-p)).mean(axis=1)
            n = held_users[active].astype(np.float64)
            q = prob[active][:, codes].clip(1e-6, 1-1e-6)
            hc = held[active][:, codes]
            aggregated = (-hc * np.log(q) - (n[:, None] - hc) * np.log1p(-q)).mean(axis=1)
            np.testing.assert_allclose(losses[name].sum(), aggregated.sum(), atol=1e-8, rtol=0.)
        rng = np.random.default_rng(SEED)
        delta = np.column_stack([losses["typed"] - losses[comparison] for comparison in ("base", "shuffled")])
        boot = np.empty((1000, 2))
        for j in range(len(boot)):
            p_user = rng.poisson(1., size=len(user_units))
            p_item = rng.poisson(1., size=len(item_units))
            weight = p_user[user_codes] * p_item[item_codes]
            boot[j] = weight @ delta / weight.sum()
        paired = {comparison: {"delta_bce": float(delta[:, k].mean()), "ci95": np.quantile(boot[:, k], [.025,.975]).tolist()}
                  for k, comparison in enumerate(("base", "shuffled"))}
        evidence[label] = {"anonymous_codes": group_codes.tolist(),
                           "bce": {name: float(v.mean()) for name, v in losses.items()}, "paired": paired}
    return {"held_items": int(active.sum()), "held_users": len(user_units), "held_item_user_pairs": len(item_rows),
            "bootstrap": "two-way independent Poisson weights on held user and item, 1000 replicates", "facets": evidence}


def history_donors(history, layout, eligible):
    known = history.select(pl.col(HIST[0]).list.eval(pl.element() > 0).list.sum()).to_series().to_numpy()
    category_sets = history["history__category_id"].to_list()
    dominant = np.asarray([np.bincount(category, minlength=64).argmax() if category else 0 for category in category_sets])
    diversity = np.asarray([len(set(category)) for category in category_sets])
    times = layout["times"]
    wave = np.searchsorted([FIT_END, TUNE_END], times, side="left")
    widths = np.searchsorted([8, 16, 32, 64, 127], known)
    diversity_bands = np.searchsorted([1, 2, 4, 8], diversity)
    group = ((wave * 64 + dominant) * 6 + widths) * 5 + diversity_bands
    assignment = shuffled_index(group, (known > 0) & eligible)
    index = np.arange(len(assignment))
    same_user = (layout["users"] > 0) & (layout["users"][assignment] == layout["users"])
    assignment[same_user] = index[same_user]
    return assignment


def preference_counts(sequence):
    item, action, source, hist_category = [np.asarray(x[:128], dtype=np.int64) for x in sequence]
    known = np.flatnonzero(item > 0)
    _, first = np.unique(item[known], return_index=True)
    event = known[first]
    weight = np.exp2(-event / 16.)
    counts = np.zeros((64, 42), dtype=np.float64)
    np.add.at(counts, (hist_category[event], action[event]), weight)
    np.add.at(counts, (hist_category[event], source[event] + 11), weight)
    return counts


def alignment_scores(frame, layout, usable_profiles, item_index, donors, eligible):
    paths = sorted((VAL / "impressions").glob("*.parquet"))
    history = pl.read_parquet(paths, columns=["feed_id", *HIST, "history__category_id"]).sort("feed_id")
    np.testing.assert_array_equal(history["feed_id"].to_numpy(), layout["feed_ids"])
    categories = frame["category_id"].to_numpy()
    actual = np.zeros((len(frame), 4), dtype=np.float32)
    shuffled_item, shuffled_user = np.zeros_like(actual), np.zeros_like(actual)
    matched_user = history_donors(history, layout, eligible)
    counts = [preference_counts(sequence) for sequence in history.select(*HIST, "history__category_id").iter_rows()]
    for k, (start, size) in enumerate(zip(layout["starts"], layout["groups"], strict=True)):
        rows = slice(start, start + size)
        a = item_index[rows]
        cats = categories[rows]
        for facet, (first_code, end_code) in enumerate(((0, 11), (11, 42))):
            bins = counts[k][:, first_code:end_code]
            other_bins = counts[matched_user[k]][:, first_code:end_code]
            total, other_total = bins.sum(axis=0), other_bins.sum(axis=0)
            user = total / max(1e-8, float(total.sum()))
            other_user = other_total / max(1e-8, float(other_total.sum()))
            conditioned = (bins[cats] + 3. * user) / (bins[cats].sum(axis=1, keepdims=True) + 3.)
            other_conditioned = (other_bins[cats] + 3. * other_user) / (other_bins[cats].sum(axis=1, keepdims=True) + 3.)
            true = usable_profiles[a, first_code:end_code]
            placebo = usable_profiles[donors[a], first_code:end_code]
            actual[rows, 2 * facet] = true @ user
            shuffled_item[rows, 2 * facet] = placebo @ user
            shuffled_user[rows, 2 * facet] = true @ other_user
            actual[rows, 2 * facet + 1] = (true * conditioned).sum(axis=1)
            shuffled_item[rows, 2 * facet + 1] = (placebo * conditioned).sum(axis=1)
            shuffled_user[rows, 2 * facet + 1] = (true * other_conditioned).sum(axis=1)
    return actual, shuffled_item, shuffled_user, matched_user != np.arange(len(matched_user))


def rank_experiment(frame, seed_scores, table, counts, alignment):
    layout = design(frame, seed_scores)
    feed, item = layout["keys"]
    size, group = layout["groups"], layout["row_group"]
    labels = layout["candidate_labels"]
    times, users = layout["times"], layout["users"]
    hold = times > FIT_END
    known_held = users[hold & (users > 0)]
    fit = ~hold & ((users <= 0) | ~np.isin(users, known_held))
    selected, kept = fit[group], hold[group]
    frozen = pl.read_parquet(R02 / "ensemble-validation.parquet").sort(*KEYS)
    verify_official_labels(frozen, VAL)
    observed = frame.filter(kept).select(*KEYS, "target").cast(frozen.select(*KEYS, "target").schema)
    if not observed.equals(frozen.select(*KEYS, "target")) or (len(observed), fit.sum()) != (662210, 7533):
        raise ValueError("Unexpected set of randomized targets")
    old = layout["exact_r02"]
    np.testing.assert_array_equal(old[kept], frozen["score"].to_numpy())
    sid = pl.read_parquet(SID).sort("feed_id")
    np.testing.assert_array_equal(layout["feed_ids"][hold], sid["feed_id"].to_numpy())
    f, i, y, r = feed[kept], item[kept], labels[kept], old[kept]
    reference = per_feed_ndcg(f, y, r)[1]
    np.testing.assert_allclose(reference, sid["r02"].to_numpy(), atol=1e-12, rtol=0)
    medium = (size[hold] >= 51) & (size[hold] <= 119)
    incumbent = np.where(medium, sid["deployment_behavioral"].to_numpy(), reference)
    index = np.searchsorted(table["item_id"].to_numpy(), item)
    np.testing.assert_array_equal(table["item_id"].to_numpy()[index], item)
    audience, flags = counts["all"]
    categories = table["category_id"].to_numpy()
    views = table["views"].to_numpy()
    cohort, estimate = estimates(audience, flags, categories)
    signals = (estimate - cohort).astype(np.float32)
    kept_codes = flags.sum(axis=0) >= 200
    donors = shuffled_index(buckets(categories, audience, views), audience > 0)
    moved = donors != np.arange(len(donors))
    signals[~moved] = 0.
    old_counts = table.select("item_log_history_users", "item_log_views", "item_engagement").to_numpy()
    observed_clicks = table["clicks"].to_numpy()
    context_expected = table["expected_context"].to_numpy()
    context_prior = np.log((observed_clicks + 3) / (context_expected + 3))
    common = np.column_stack((layout["matrix"], old_counts[index], np.log1p(views[index]),
                              context_prior[index], np.log1p(audience[index]), moved[index])).astype(np.float32)
    if alignment:
        normalized = (signals / np.sqrt(0.02 + cohort * (1. - cohort))).astype(np.float32)
        normalized[:, ~kept_codes] = 0.
        typed, placebo, user_placebo, swapped_user = alignment_scores(frame, layout, normalized, index, donors, fit | hold)
        common = np.column_stack((common, signals[index][:, kept_codes]))
    else:
        typed, placebo = signals[index][:, kept_codes], signals[donors[index]][:, kept_codes]
    fit_sizes = size[fit]
    starts = np.r_[0, fit_sizes.cumsum()[:-1]]
    target = labels[selected] / np.repeat(np.add.reduceat(labels[selected], starts), fit_sizes)
    anchor = (4. * (old - 0.5) / size[group]).astype(np.float64)
    params = dict(COMMON, objective=objective(anchor[selected], target, starts, fit_sizes), num_leaves=15,
                  min_data_in_leaf=256, learning_rate=0.035, lambda_l2=6., max_bin=63)
    predictions = {"r02": reference, "incumbent": incumbent}
    arms = [("base", None), ("typed", typed), ("shuffled", placebo)]
    if alignment:
        arms.append(("user_shuffled", user_placebo))
    for name, extra in arms:
        x = common if extra is None else np.column_stack((common, extra))
        data = lgb.Dataset(x[selected], np.zeros(int(selected.sum()), dtype=np.float32))
        model = lgb.train(params, data, num_boost_round=64)
        score = anchor[kept] + model.predict(x[kept], num_threads=COMMON["num_threads"])
        rank = ordinal(f, i, score)
        predictions[name] = per_feed_ndcg(f, y, rank)[1]
        blend = per_feed_ndcg(f, y, ordinal(f, i, 3 * r + rank))[1]
        predictions[f"sid_{name}"] = np.where(medium, incumbent, blend)
        print(json.dumps({"arm": name, "fit_feeds": int(fit.sum())}), flush=True)
    contrasts = (("typed", "base"), ("typed", "shuffled"), ("typed", "r02"),
                 ("sid_typed", "sid_base"), ("sid_typed", "sid_shuffled"), ("sid_typed", "incumbent"))
    if alignment:
        contrasts += (("typed", "user_shuffled"), ("sid_typed", "sid_user_shuffled"))
    early = times[hold] <= TUNE_END
    waves = {}
    for wave, group_mask in (("early", early), ("late", ~early)):
        rows = group_mask[np.repeat(np.arange(hold.sum()), size[hold])]
        covered = moved[index[kept]][rows]
        positive = y[rows] > 0
        waves[wave] = {"feeds": int(group_mask.sum()), "candidates": int(rows.sum()),
                       "candidates_with_history": int((audience[index[kept]][rows] > 0).sum()),
                       "candidates_with_history_without_production_impressions": int((covered & (views[index[kept]][rows] == 0)).sum()),
                       "candidates_with_placebo_match": int(covered.sum()),
                       "positives_with_match": int((covered & positive).sum()), "positives": int(positive.sum()),
                       "ndcg": {name: float(s[group_mask].mean()) for name,s in predictions.items()},
                       "paired": {f"{a}_vs_{b}": paired_bootstrap((predictions[a]-predictions[b])[group_mask],
                                                                  users[hold][group_mask]) for a,b in contrasts}}
        if alignment:
            waves[wave]["user_histories_swapped"] = int(swapped_user[hold][group_mask].sum())
    return {"fit_feeds": int(fit.sum()), "num_profile_fields": int(kept_codes.sum()), "waves": waves}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--alignment", action="store_true")
    args = parser.parse_args()
    record = json.loads(args.manifest.read_text())
    if len(record) != 62:
        raise ValueError("Expected 62 published raw production parts")
    validation = pl.scan_parquet(sorted((VAL / "impressions").glob("*.parquet")))
    blocked = validation.filter(pl.col("user_id") > 0).select(pl.col("user_id").unique()).collect()["user_id"].implode()
    first = validation.select(pl.col("timestamp").min()).collect().item()
    candidates = (validation.select("item_id", "category_id").explode("item_id", "category_id").sort("item_id", "category_id")
                  .unique(subset="item_id", maintain_order=True).collect())
    ids = candidates.filter(pl.col("item_id") > 0)["item_id"].implode()
    members = read_population([Path(entry["path"]) for _,entry in sorted(record.items())], ids, blocked, first)
    item, observed = item_counts(members)
    table = (candidates.join(pl.read_parquet(FULL, columns=["item_id", "views", "clicks", "expected_context"]),
                             on="item_id", validate="1:1", how="left")
             .join(pl.read_parquet(LEGACY, columns=["item_id", "item_log_history_users", "item_log_views", "item_engagement"]),
                   on="item_id", validate="1:1", how="left").sort("item_id")
             .with_columns(pl.exclude("item_id", "category_id", "item_engagement").fill_null(0),
                           pl.col("item_engagement").fill_null(1)))
    active_index = np.searchsorted(table["item_id"].to_numpy(), item)
    np.testing.assert_array_equal(table["item_id"].to_numpy()[active_index], item)
    unique_members = len(members)
    evidence = witness(observed, table["category_id"].to_numpy()[active_index], members, item)
    del members
    print(json.dumps({"item_user_pairs": unique_members, "history_items": len(item), "witness": evidence}), flush=True)
    all_audience = np.zeros(len(table), dtype=np.int64)
    all_flags = np.zeros((len(table), len(observed["all"][1].T)), dtype=np.int32)
    all_audience[active_index] = observed["all"][0]
    all_flags[active_index] = observed["all"][1]
    frame, seed_scores = load_frame()
    result = {"raw_shards": {name: part["crc32"] for name, part in sorted(record.items())},
              "first_randomized": first, "history_item_users": unique_members, "history_items": len(item),
              "witness": evidence,
              "ranking": rank_experiment(frame, seed_scores, table, {"all": (all_audience, all_flags)}, args.alignment)}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()

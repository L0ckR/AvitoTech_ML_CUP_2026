"""Audit which held top-three proposal sources add known-label swap headroom."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import (
    checked_scores, digest, independent_ensemble, ordinal, paired_bootstrap, per_feed_ndcg,
)
from experiments.target_039.learner.fit import FIT_END, R02, SCORES
from experiments.target_039.structural_audit.top.audit import checked_custom, data
from experiments.target_039.top_swap_fusion.measure import load_scores

TARGET_GAP = 0.0187610549
DRAWS = 128
FAMILIES = {
    "trees": ("catboost", "lightgbm", "catboost_position"),
    "depth": ("depth2",),
    "candidate_history": ("interaction", "conditional_epoch0"),
    "production_continuation": ("p_wide", "p_repeat", "r_wide", "r_only"),
    "semantic_next": ("sid_behavioral",),
}
INITIAL = ("r02", "catboost", "lightgbm")
DEPTH_CONTROLS = ("p_repeat", "p_wide", "conditional_epoch0", "depth2", "sid_behavioral")


def alternative_ranks(expected, feed, item, target, threads):
    """Recreate original tree predictions and read existing paired neural forecasts."""
    ranks, sources = {}, {}
    trees = load_scores(threads).filter(pl.col("timestamp") > FIT_END)
    columns = ("feed_id", "item_id", "target")
    np.testing.assert_array_equal(trees.select(columns).to_numpy(), expected.select(columns).to_numpy())
    for name, file in (("catboost", "catboost.cbm"), ("lightgbm", "lightgbm.txt")):
        ranks[name] = ordinal(feed, item, trees[name].to_numpy())
        sources[name] = digest(Path("solution") / file)
    root = Path("/tmp/avito-fulltrain/target-039-results")
    single = {
        "catboost_position": (
            Path("/tmp/avito-ml-cup-2026/scale-position-r01/validation_predictions.parquet"),
            ["catboost_position"],
        ),
        "depth2": (root / "depth-039/runs/depth2/validation_predictions.parquet", ["score"]),
        "interaction": (
            root / "late-interaction-resume-039-validation/runs/broad/validation_predictions.parquet", ["score"],
        ),
        "conditional_epoch0": (
            Path("/tmp/avito-target039/interaction-components.parquet"),
            ["conditional_backbone", "conditional_interaction"],
        ),
    }
    for name, (source, columns) in single.items():
        ranks[name] = ordinal(feed, item, checked_custom(source, expected, columns))
        sources[name] = digest(source)

    coverage = Path("/tmp/avito-production-coverage-kaggle-results-v1")
    sid = Path("/tmp/avito-fulltrain/sid-next-results/sid-next/runs/behavioral")
    paired = {
        "p_wide": [coverage / f"seed-{seed}/wide/validation-P.parquet" for seed in (42, 666)],
        "p_repeat": [coverage / f"seed-{seed}/repeat/validation-P.parquet" for seed in (42, 666)],
        "r_wide": [coverage / f"seed-{seed}/wide/validation-R.parquet" for seed in (42, 666)],
        "r_only": [coverage / f"seed-{seed}/r_only/validation-R.parquet" for seed in (42, 666)],
        "sid_behavioral": [sid / f"seed-{seed}/validation_predictions.parquet" for seed in (42, 666)],
    }
    for name, files in paired.items():
        parts = [checked_scores(source, expected) for source in files]
        for part in parts:
            np.testing.assert_array_equal(part["target"].to_numpy(), target)
        ranks[name] = independent_ensemble(parts)
        sources[name] = {str(file): digest(file) for file in files}
    seeds = [ordinal(feed, item, trees[name].to_numpy()) for name in SCORES[:3]]
    return ranks, seeds, sources


def top_rows(feed, item, scores, starts):
    return np.lexsort((item, -scores, feed))[starts[:, None] + np.arange(3)]


def source_support(feed, target, ranks, gains, original, masks, sizes, baseline, short_late, late):
    family_maxima = {
        name: np.maximum.reduce([gains[source].max(1) for source in members]).clip(0)
        for name, members in FAMILIES.items()
    }
    all_sources = np.maximum.reduce([original, *family_maxima.values()])
    output = {}
    for label, mask in masks.items():
        count = int(mask.sum())
        active = mask & ~((sizes >= 51) & (sizes <= 119))
        result = {
            "feeds": count, "active_feeds": int(active.sum()), "r02": float(baseline[mask].mean()),
            "short_feeds": int((mask & (sizes <= 50)).sum()),
            "best_possible_r02_cb_lgb": float(original[active].sum() / count),
            "best_possible_all": float(all_sources[active].sum() / count),
            "rankers": {}, "families": {},
        }
        if label == "late_short":
            possible = np.sort(all_sources[short_late])[::-1].cumsum()
            needed = TARGET_GAP * int(late.sum())
            required = int(np.searchsorted(possible, needed) + 1) if possible[-1] >= needed else None
            result["minimum_perfect_swaps_for_gap_over_whole_late"] = required
            result["known_label_fraction_of_short_feeds_for_gap"] = required / count if required else None
        for source, value in gains.items():
            best = value.max(1).clip(0)
            first = value[:, 0]
            result["rankers"][source] = {
                "standalone_ndcg": float(per_feed_ndcg(feed, target, ranks[source])[1][mask].mean()),
                "swap_top1_gain": float(first[active].sum() / count),
                "swap_top1_good": int(((first > 0) & active).sum()),
                "swap_top1_bad": int(((first < 0) & active).sum()),
                "oracle_top3_incr_to_existing": float((best - original).clip(0)[active].sum() / count),
                "oracle_top3_incr_feeds": int(((best > original) & active).sum()),
            }
        for family, best in family_maxima.items():
            rest = np.maximum.reduce([original, *[g for name, g in family_maxima.items() if name != family]])
            result["families"][family] = {
                "incr_after_all_others": float((best - rest).clip(0)[active].sum() / count),
                "useful_feeds_not_in_any_other_family": int(((best > 0) & (rest == 0) & active).sum()),
            }
        output[label] = result
    return output


def match_depths(tops, gain, original, ordering, positions, starts, sizes, early, disagree, groups):
    strata = defaultdict(list)
    for idx in np.flatnonzero(sizes <= 50):
        strata[bool(early[idx]), int(sizes[idx]), bool(disagree[idx])].append(idx)
    exchangeable = [np.array(row) for row in strata.values() if len(row) > 1]
    movable = np.concatenate(exchangeable)
    results = {}
    for name in DEPTH_CONTROLS:
        depths = positions[tops[name]]
        placebo = np.zeros(len(sizes))
        rng = np.random.default_rng(20261117)
        for _ in range(DRAWS):
            shuffled = depths.copy()
            for group in exchangeable:
                shuffled[group] = depths[rng.permutation(group)]
            best = gain(ordering[starts[:, None] + shuffled]).max(1).clip(0)
            placebo += (best - original).clip(0) / DRAWS
        real = (gain(tops[name]).max(1) - original).clip(0)
        results[name] = {}
        for split, wave in (("early", early), ("late", ~early)):
            active = wave & (sizes <= 50)
            results[name][split] = {
                "feeds": int(active.sum()),
                "movable_feeds": int(active[movable].sum()),
                "real_additional_oracle_short_ndcg": float(real[active].mean()),
                "permuted": float(placebo[active].mean()),
                "paired_difference": paired_bootstrap((real - placebo)[active], groups[active]),
            }
    return results


def promote_by_votes(feed, item, base, tops, gain, starts, sizes, early, disagree, groups):
    incumbent = tops["r02"][:, 0]
    eligible = ~((sizes >= 51) & (sizes <= 119))
    results = {}
    for limit in (1, 3):
        votes = np.zeros(len(feed), dtype=np.int32)
        for members in FAMILIES.values():
            nominations = np.unique(np.concatenate([tops[name][:, :limit].ravel() for name in members]))
            votes[nominations] += 1
        winning = np.lexsort((item, -base, -votes, feed))[starts]
        promote = (votes[winning] > votes[incumbent]) & (votes[winning] >= 2) & eligible
        for use_disagreement in (False, True):
            edit = promote & disagree if use_disagreement else promote
            delta = gain(np.where(edit, winning, incumbent))
            name = f"top{limit}" + ("_base_seed_disagreement" if use_disagreement else "")
            results[name] = {}
            for split, wave in (("early", early), ("late", ~early)):
                for subset, active in ((split, wave), (f"{split}_short", wave & (sizes <= 50))):
                    results[name][subset] = {
                        "edits": int((edit & active).sum()),
                        "difference": paired_bootstrap(delta[active], groups[active]),
                    }
    return results


def run(threads):
    meta, expected = data()
    feed, item, target = (expected[name].to_numpy() for name in ("feed_id", "item_id", "target"))
    ids, starts, sizes = np.unique(feed, return_index=True, return_counts=True)
    np.testing.assert_array_equal(ids, meta["feed_id"].to_numpy())
    if sizes.min() < 3:
        raise ValueError("The source audit requires at least three candidates per held feed")
    early = meta["tuning"].to_numpy()
    users = meta["user_id"].to_numpy()
    groups = np.where(users > 0, users, -1 - ids)
    original_file = R02 / "ensemble-validation.parquet"
    base = ordinal(feed, item, checked_scores(original_file, expected, labels=True)["score"].to_numpy())
    ranks, seeds, sources = alternative_ranks(expected, feed, item, target, threads)
    np.testing.assert_array_equal(base, ordinal(feed, item, sum(seeds)))
    ranks = {"r02": base, **ranks}
    order = np.lexsort((item, -base, feed))
    tops = {name: top_rows(feed, item, rank, starts) for name, rank in ranks.items()}
    first = tops["r02"][:, 0]
    first_votes = np.stack([top_rows(feed, item, rank, starts)[:, 0] for rank in seeds])
    disagree = np.any(first_votes != first_votes[0], axis=0)
    positions = (np.repeat(sizes, sizes) - base).astype(np.int64)
    discount = 1 / np.log2(np.arange(sizes.max()) + 2)
    positives = np.add.reduceat(target.astype(np.int64), starts)
    idcg = np.r_[0.0, discount.cumsum()][positives]
    if not (idcg > 0).all():
        raise ValueError("Expected every held feed to contain a positive")

    def gain(selected):
        shape = (-1,) + (1,) * (selected.ndim - 1)
        difference = target[selected].astype(float) - target[first].reshape(shape)
        return difference * (1 - discount[positions[selected]]) / idcg.reshape(shape)

    gains = {name: gain(selected) for name, selected in tops.items()}
    original = np.maximum.reduce([gains[name].max(1) for name in INITIAL]).clip(0)
    short_late = ~early & (sizes <= 50)
    masks = {"early_short": early & (sizes <= 50), "late_short": short_late, "late": ~early}
    support = source_support(feed, target, ranks, gains, original, masks, sizes,
                             per_feed_ndcg(feed, target, base)[1], short_late, ~early)
    control = match_depths(tops, gain, original, order, positions, starts, sizes, early, disagree, groups)
    voting = promote_by_votes(feed, item, base, tops, gain, starts, sizes, early, disagree, groups)
    return {
        "candidate_rows": len(expected), "feeds": len(meta), "target_gap": TARGET_GAP,
        "r02_sha256": digest(original_file), "sources_sha256": sources,
        "depth_permutations": DRAWS, "support": support, "depth_matched_short": control,
        "family_voting": voting,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.threads), indent=2, allow_nan=False) + "\n")

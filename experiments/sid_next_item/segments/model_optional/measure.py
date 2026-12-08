"""Screen fixed, label-free uncertainty and disagreement gates for next-item SID."""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [
    str(ROOT / "experiments/neural_fulltrain_20261117"),
    str(ROOT / "experiments/neural_hypotheses_20261117"),
]
from compare import checked_scores, ordinal
from joint_analysis import holm, paired_statistics

R02 = Path("/tmp/avito-fulltrain/results/train-r02")
NEXT = Path("/tmp/avito-fulltrain/sid-next-results/sid-next")
PER_FEED = ROOT / "solution/sid-next-item-20261118/per_feed.parquet"
QUANT_FEATURES = (
    "r02_logit_margin",
    "r02_rank_margin",
    "sid_logit_margin",
    "mean_sid_rank_displacement",
)
BOOLEAN_FEATURES = ("r02_unanimous_top", "sid_agrees_on_new_top")
TARGETS = ("r02", "deployment_shuffled")


def margin(matrix, size):
    if size < 2:
        return 0.0
    return float(np.diff(np.partition(matrix, -2)[-2:])[0])


def standardize(matrix):
    centered = matrix - matrix.mean(axis=1, keepdims=True)
    std = centered.std(axis=1, keepdims=True)
    return np.divide(centered, std, out=np.zeros_like(centered), where=std > 0)


def score_features(test=False):
    name = "submission.parquet" if test else "validation_predictions.parquet"
    baseline = checked_scores(R02 / (
        "submission-ensemble.parquet" if test else "ensemble-validation.parquet"
    ), labels=not test)
    feed, item = (baseline[key].to_numpy() for key in ("feed_id", "item_id"))

    def prediction(root, seed):
        return checked_scores(root / f"seed-{seed}" / name, baseline, labels=not test)["score"].to_numpy()

    incumbent = np.stack([prediction(R02, seed) for seed in (666, 42, 2026)])
    arms = {
        arm: np.stack([prediction(NEXT / "runs" / arm, seed) for seed in (666, 42)])
        for arm in ("behavioral", "shuffled")
    }
    incumbent_ranks = np.stack([ordinal(feed, item, scores) for scores in incumbent])
    arm_ranks = {
        arm: np.stack([ordinal(feed, item, scores) for scores in array])
        for arm, array in arms.items()
    }
    r02_prefix = incumbent_ranks.mean(axis=0)
    if not np.array_equal(ordinal(feed, item, r02_prefix), baseline["score"].to_numpy()):
        raise ValueError("r02 component score ranks did not reproduce the archived ensemble")
    _, starts, counts = np.unique(feed, return_index=True, return_counts=True)
    if len(starts) != (28595 if test else 6880):
        raise ValueError("Unexpected evaluation feed coverage")
    values = {
        arm: {key: [] for key in (*QUANT_FEATURES, *BOOLEAN_FEATURES)} for arm in arms
    }
    for start, size in zip(starts, counts):
        loc = slice(start, start + size)
        scale = max(size - 1, 1)
        r02_ranks = incumbent_ranks[:, loc]
        common = {
            "r02_unanimous_top": len(np.unique(r02_ranks.argmax(axis=1))) == 1,
            "r02_logit_margin": margin(standardize(incumbent[:, loc]).mean(axis=0), size),
            "r02_rank_margin": margin(r02_prefix[loc] / scale, size),
        }
        top = r02_prefix[loc].argmax()
        for arm, logits in arms.items():
            ranks = arm_ranks[arm][:, loc]
            arm_top = ranks.argmax(axis=1)
            features = {
                **common,
                "sid_logit_margin": margin(standardize(logits[:, loc]).mean(axis=0), size),
                "mean_sid_rank_displacement": np.abs(r02_prefix[loc] - ranks.mean(axis=0)).mean() / scale,
                "sid_agrees_on_new_top": arm_top[0] == arm_top[1] and arm_top[0] != top,
            }
            for key, value in features.items():
                values[arm][key].append(value)
    return feed[starts], {
        arm: {key: np.asarray(v) for key, v in series.items()}
        for arm, series in values.items()
    }


def thresholds(features, early):
    return {
        key: np.quantile(features[key][early], [.25, .75]).tolist()
        for key in QUANT_FEATURES
    }


def rules(features, limits):
    masks = {}
    for key, (low, high) in limits.items():
        masks[f"{key}_low"] = features[key] <= low
        masks[f"{key}_high"] = features[key] >= high
    for key in BOOLEAN_FEATURES:
        masks[f"{key}_yes"] = features[key]
        masks[f"{key}_no"] = ~features[key]
    return masks


def slice_stats(gain, users, select, bootstrap=True):
    if select.sum() < 2:
        raise ValueError("Too few feeds on this mask for paired statistics")
    if bootstrap:
        return paired_statistics(gain[select], users[select])
    return {"delta_ndcg": float(gain[select].mean()), "feeds": int(select.sum())}


def measure():
    feed_ids, features = score_features()
    metrics = pl.read_parquet(PER_FEED).sort("feed_id")
    if not np.array_equal(metrics["feed_id"], feed_ids):
        raise ValueError("Validation score features do not match the metric feed universe")
    early = metrics["tuning"].to_numpy()
    late = ~early
    users = metrics["user_cluster"].to_numpy()
    b = metrics["deployment_behavioral"].to_numpy()
    r02 = metrics["r02"].to_numpy()
    shuffle = metrics["deployment_shuffled"].to_numpy()
    contrasts = {"r02": b - r02, "deployment_shuffled": b - shuffle}
    limits = {arm: thresholds(data, early) for arm, data in features.items()}
    masks = {arm: rules(data, limits[arm]) for arm, data in features.items()}
    objectives = {}
    for name, select in masks["behavioral"].items():
        early_mask = early & select
        n = early_mask.sum()
        if n >= 200:
            objectives[name] = (min(g[early_mask].sum() for g in contrasts.values()) / early.sum(), n)
    eligible = {name: stats for name, stats in objectives.items() if stats[0] > 0}
    selected = min(eligible, key=lambda key: (-eligible[key][0], -eligible[key][1], key)) if eligible else None
    rows = {}
    for name, select in masks["behavioral"].items():
        row = {}
        for split, part in (("tuning", early), ("late", late)):
            in_group = part & select
            row[split] = {key: slice_stats(gain, users, in_group, bootstrap=split == "late") for key, gain in contrasts.items()}
        row["late_joint_p"] = max(stat["p_signflip_two_sided"] for stat in row["late"].values())
        row["early_selection_value"] = float(objectives[name][0]) if name in objectives else None
        rows[name] = row
    for row, p_adjusted in zip(rows.values(), holm([row["late_joint_p"] for row in rows.values()])):
        row["late_joint_p_holm"] = float(p_adjusted)
    policy = {}
    if selected:
        active = masks["behavioral"][selected]
        symmetric = masks["shuffled"][selected]
        policy_contrasts = {
            "r02": (b - r02) * active,
            "matched_mask_shuffled": (b - shuffle) * active,
            "symmetric_shuffled": (b - r02) * active - (shuffle - r02) * symmetric,
            "unconditional_sid": (b - r02) * active - (b - r02),
        }
        for split, part in (("tuning", early), ("late", late)):
            policy[split] = {
                "active": int((part & active).sum()),
                "active_symmetric_shuffled": int((part & symmetric).sum()),
                "total": int(part.sum()),
                "comparisons": {key: paired_statistics(gain[part], users[part]) for key, gain in policy_contrasts.items()},
            }
        test_feed, test_features = score_features(test=True)
        test_mask = rules(test_features["behavioral"], limits["behavioral"])[selected]
        policy["test_coverage"] = {"active": int(test_mask.sum()), "total": len(test_feed)}
    (HERE / "results.json").write_text(json.dumps({
        "thresholds": limits,
        "segments": rows,
        "selected_gate": selected,
        "gated_policy": policy,
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    measure()

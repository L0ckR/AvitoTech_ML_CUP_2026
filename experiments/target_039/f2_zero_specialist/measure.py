"""Compare true zero-f2 training sublists with size-, outcome- and rank-matched sublists."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import lightgbm as lgb
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parent / "new_signal")]

from category_slots import Slots
from experiments.target_039.new_signal.positive_regimes import (
    FIT_END, PREPARED, R02, TUNE_END, design, load_frame, paired_bootstrap, per_feed_ndcg, score_frame,
)
from experiments.target_039.strong_supervision.measure import objective

SEED = 20261119
BINS = 5
FIELDS = tuple(f"f{i}" for i in range(1, 6))
KEYS = ("feed_id", "item_id")
SID = HERE.parents[2] / "solution/sid-next-item-20261118/per_feed.parquet"
RAW = Path("/tmp/avito-model-plan/real_val/impressions")


def rows_from_raw(frame):
    candidate = (*KEYS, "target", "category_id", *FIELDS)
    archived = pl.read_parquet(sorted((PREPARED / "val").glob("*.parquet")), columns=list(candidate)).sort(KEYS)
    official = (
        pl.scan_parquet(sorted(RAW.glob("*.parquet"))).select(candidate)
        .explode(candidate[1:]).select(pl.col(name).cast(archived.schema[name]) for name in candidate)
        .sort(KEYS).collect(engine="streaming")
    )
    if not official.equals(archived):
        raise ValueError("Prepared raw numerical values, categories or labels do not match official data")
    if not official.select(*KEYS, "target", "category_id").equals(frame.select(*KEYS, "target", "category_id")):
        raise ValueError("Numerical fields do not align with the OOF-ranker keys and labels")
    return official.select(FIELDS).to_numpy(order="c")


def placebo_selection(actual, fit, row_group, labels, rank_bin):
    cell = row_group * (BINS * 2) + labels.astype(np.int64) * BINS + rank_bin
    fit_indices = np.flatnonzero(fit)
    order = fit_indices[np.argsort(cell[fit], kind="stable")]
    groups = np.split(order, np.flatnonzero(np.diff(cell[order])) + 1)
    control = np.zeros(len(actual), dtype=bool)
    rng = np.random.default_rng(SEED)
    for group in groups:
        size = actual[group].sum()
        if not size:
            continue
        # Minimize identity overlap subject to exactly matching every cell.
        offered = np.r_[rng.permutation(group[~actual[group]]), rng.permutation(group[actual[group]])]
        control[offered[:size]] = True
    count = np.bincount(cell[actual], minlength=cell.max() + 1)
    control_count = np.bincount(cell[control], minlength=cell.max() + 1)
    np.testing.assert_array_equal(control_count, count)
    if not np.all(fit[actual | control]) or np.array_equal(control, actual):
        raise ValueError("Degenerate or heldout rank-bin control")
    return control


def train_arm(inputs, labels, anchor, group, mask, threads):
    ids, sizes = np.unique(group[mask], return_counts=True)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    y = labels[mask]
    labeled = np.add.reduceat(y, starts)
    if np.any(labeled == 0) or np.any(labeled >= sizes):
        raise ValueError("Every supervised sublist requires both classes")
    target = y / np.repeat(labeled, sizes)
    params = dict(
        num_threads=threads, objective=objective(anchor[mask], target, starts, sizes), num_leaves=15,
        min_data_in_leaf=128, max_bin=63, learning_rate=0.035, lambda_l2=6.,
        deterministic=True, force_col_wise=True, seed=SEED, verbosity=-1, metric="None",
    )
    dataset = lgb.Dataset(inputs[mask], np.zeros(len(y), dtype=np.float32))
    model = lgb.train(params, dataset, num_boost_round=32)
    return model, {"feeds": len(ids), "candidates": len(y), "positives": int(y.sum())}


def run(threads):
    frame, raw = load_frame()
    numeric = rows_from_raw(frame)
    data = design(frame, raw)
    row_group, sizes, labels = (data[k] for k in ("row_group", "groups", "candidate_labels"))
    times, users, anchor, baseline = (data[k] for k in ("times", "users", "anchor", "exact_r02"))
    feed, item = data["keys"]
    zero = numeric[:, 1] == 0
    held_feeds = times > FIT_END
    held_users = users[held_feeds & (users > 0)]
    fit_feeds = ~held_feeds & ~np.isin(users, held_users)
    fit, held = fit_feeds[row_group], held_feeds[row_group]
    if (int(fit_feeds.sum()), int(held_feeds.sum()), int(held.sum())) != (7533, 6880, 662210):
        raise ValueError("Unexpected official holdout and OOF cohort sizes")
    held_score = score_frame(R02 / "ensemble-validation.parquet", frame.filter(held)).to_numpy()
    np.testing.assert_array_equal(baseline[held], held_score)

    zero_size = np.bincount(row_group[zero], minlength=len(times))
    zero_pos = np.bincount(row_group[zero], weights=labels[zero], minlength=len(times))
    supervised = fit_feeds & (zero_pos > 0) & (zero_pos < zero_size)
    specialist = zero & supervised[row_group]
    rank_bin = np.minimum(BINS - 1, ((baseline - 1) * BINS / sizes[row_group]).astype(np.int32))
    placebo = placebo_selection(specialist, supervised[row_group], row_group, labels, rank_bin)
    inputs = np.column_stack((data["matrix"], numeric)).astype(np.float32, copy=False)
    models, training = {}, {}
    for name, selected in (("pooled", fit), ("specialist", specialist), ("placebo", placebo)):
        models[name], training[name] = train_arm(inputs, labels, anchor, row_group, selected, threads)
    if training["placebo"] != training["specialist"]:
        raise ValueError("Specialist and placebo training budgets differ")
    print("Fit", json.dumps(training), flush=True)

    _, r02 = per_feed_ndcg(feed[held], labels[held], held_score)
    official_sid = pl.read_parquet(SID).sort("feed_id")
    np.testing.assert_array_equal(official_sid["feed_id"], data["feed_ids"][held_feeds])
    np.testing.assert_allclose(official_sid["r02"], r02, atol=1e-12, rtol=0)
    sid_gate = (sizes[held_feeds] >= 51) & (sizes[held_feeds] <= 119)
    incumbent = np.where(sid_gate, official_sid["deployment_behavioral"].to_numpy(), r02)
    held_zero = zero[held]
    held_category = frame["category_id"].to_numpy()[held].astype(np.int16)
    priorities = {name: anchor[held] + model.predict(inputs[held], num_threads=threads) for name, model in models.items()}
    priorities["oracle"] = held_score + (held_score.max() + 1) * labels[held]
    contrasts = {
        "specialist_vs_pooled": ("specialist", "pooled"),
        "specialist_vs_placebo": ("specialist", "placebo"),
        "specialist_vs_incumbent": ("specialist", "incumbent"),
        "pooled_vs_incumbent": ("pooled", "incumbent"),
        "oracle_vs_incumbent": ("oracle", "incumbent"),
    }
    report = {}
    modes = {
        "zero_slots": held_zero.astype(np.int16),
        "zero_slots_same_category": np.where(held_zero, held_category + 1, 0),
    }
    for mode, group in modes.items():
        slots = Slots(feed[held], item[held], group, held_score)
        metrics = {"incumbent": incumbent}
        raw_metrics = {"r02": r02}
        for name, p in priorities.items():
            placed = slots.assign(np.where(held_zero, p, held_score))
            slots.verify(placed)
            np.testing.assert_array_equal(placed[~held_zero], held_score[~held_zero])
            quality = per_feed_ndcg(feed[held], labels[held], placed)[1]
            raw_metrics[name] = quality
            metrics[name] = np.where(sid_gate, incumbent, quality)
        report[mode] = {}
        for wave, mask in (("early", times[held_feeds] <= TUNE_END), ("late", times[held_feeds] > TUNE_END)):
            report[mode][wave] = {
                "feeds": int(mask.sum()),
                "feeds_at_least_two_zeroes": int((mask & (zero_size[held_feeds] >= 2)).sum()),
                "positive_zero_candidates": int(zero_pos[held_feeds][mask].sum()),
                "ndcg": {name: float(values[mask].mean()) for name, values in metrics.items()},
                "no_sid_preservation_ndcg": {name: float(values[mask].mean()) for name, values in raw_metrics.items()},
                "preserve_sid_contrasts": {
                    n: paired_bootstrap((metrics[a] - metrics[b])[mask], users[held_feeds][mask])
                    for n, (a, b) in contrasts.items()
                },
            }
    return {
        "fit_cohort_feeds": int(fit_feeds.sum()), "held_candidate_keys_labels_fields_verified": int(held.sum()),
        "all_candidate_keys_labels_fields_verified": len(labels),
        "control_matching": {
            "r02_rank_bins": BINS, "per_feed_size_and_label_count_matched": True,
            "frac_shared_exact_f2_zero_rows": float((placebo & specialist).sum() / specialist.sum()),
        },
        "training": training, "validation": report,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    result = run(args.threads)
    args.output.write_text(json.dumps(result, indent=2) + "\n")

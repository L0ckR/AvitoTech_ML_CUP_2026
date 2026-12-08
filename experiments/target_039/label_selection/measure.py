"""Match near-top training mistakes against same-time slates and a paired lottery."""

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.target_039.learning_scale.measure import (
    CACHE,
    FEED_VISITS,
    FIT_END,
    R02,
    SEEDS,
    TUNE_END,
    ResidualHeads,
    evaluate_arm,
    ordinal,
    paired_bootstrap,
    read,
    reference,
    schedule,
    train,
)

EDGES = (31, 51, 81, 120, 180)
ARMS = ("near_top", "lottery", "other")


def fit_slates(cache, pack, times):
    columns = ["feed_id", "item_id", "target"]
    frame = pl.read_parquet(cache / "validation.parquet", columns=columns)
    old = times <= FIT_END
    use = np.repeat(old, pack["counts"])
    feeds, items, y = (frame[k].to_numpy()[use] for k in columns)
    groups = pack["counts"][old]
    starts = np.r_[0, groups.cumsum()[:-1]]
    offline = ordinal(feeds, items, pack["fixed"][use])
    rank = np.repeat(groups, groups) - offline + 1
    best_positive = np.minimum.reduceat(np.where(y > 0, rank, np.inf), starts)
    positives = np.add.reduceat(y.astype(np.int64), starts)
    if len(best_positive) != 7543 or not np.isfinite(best_positive).all():
        raise ValueError("Unexpected fit coverage or labels")
    strata = np.column_stack([times[old], np.digitize(groups, EDGES), positives])
    return np.flatnonzero(old), strata, groups, best_positive


def match(strata, lengths, near, rng):
    _, reverse = np.unique(strata, axis=0, return_inverse=True)
    order = np.argsort(reverse, kind="stable")
    boundaries = np.flatnonzero(np.diff(reverse[order])) + 1
    matches = []
    for rows in np.split(order, boundaries):
        one, other = rows[near[rows]], rows[~near[rows]]
        if not len(one) or not len(other):
            continue
        distance = np.abs(lengths[one, None] - lengths[other][None, :])
        index = linear_sum_assignment(distance + 1e-3 * rng.random(distance.shape))
        matches.append(np.column_stack((one[index[0]], other[index[1]])))
    pairs = np.concatenate(matches)
    if len(pairs) != 1105 or len(np.unique(pairs)) != 2 * len(pairs):
        raise ValueError("Unexpected eligibility or duplicate matched slate")
    np.testing.assert_array_equal(strata[pairs[:, 0]], strata[pairs[:, 1]])
    return pairs


def run(cache, ref, output, threads):
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    pack, held, x, times, _ = read(cache)
    eval_score, r02, ev_times, users, _ = reference(held, ref)
    raw = held["raw"].to_numpy()
    ids, strata, lengths, best = fit_slates(cache, pack, times)
    near = (2 <= best) & (best <= 10)
    values, records = {}, {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        initial = ResidualHeads()
        pairs = match(strata, lengths, near, rng)
        common = np.setdiff1d(np.arange(len(ids)), pairs.ravel())
        lottery_choice = pairs[np.arange(len(pairs)), rng.integers(2, size=len(pairs))]
        partner = {
            "near_top": pairs[:, 0],
            "lottery": lottery_choice,
            "other": pairs[:, 1],
        }
        total = len(common) + len(pairs)
        cycles = int(np.ceil(FEED_VISITS / total))
        permutation = np.asarray([rng.permutation(total) for _ in range(cycles)])
        slots = schedule(np.arange(total), permutation)
        values[seed] = {}
        records[seed] = {"matches": len(pairs), "shared_feeds": len(common), "arms": {}}
        for arm in ARMS:
            chosen = np.r_[common, partner[arm]]
            schedule_rows = tuple(ids[chosen][order] for order in slots)
            model = copy.deepcopy(initial)
            experiment = train(model, pack, schedule_rows, False)
            values[seed][arm] = eval_score(evaluate_arm(model, x, raw, False))
            stream = np.concatenate(schedule_rows)
            records[seed]["arms"][arm] = {
                "fit_feeds": len(chosen),
                "fit_candidates": int(lengths[chosen].sum()),
                "near_top_share": float(near[chosen].mean()),
                "anchor_top1_share": float((best[chosen] == 1).mean()),
                "candidate_visits": int(pack["counts"][stream].sum()),
                "feed_order_sha256": hashlib.sha256(stream.tobytes()).hexdigest(),
                "fit": experiment,
            }
            print(
                json.dumps({"seed": seed, "arm": arm, **records[seed]["arms"][arm]}),
                flush=True,
            )

    avg = {arm: np.mean([m[arm] for m in values.values()], axis=0) for arm in ARMS}
    avg.update(r02=r02, production=eval_score(raw))
    comparisons = (
        ("near_top", "lottery"),
        ("near_top", "other"),
        ("lottery", "other"),
        ("near_top", "r02"),
        ("lottery", "r02"),
        ("near_top", "production"),
    )
    result = {
        "training": records,
        "held": {
            wave: {
                "feeds": int(mask.sum()),
                "ndcg": {arm: float(v[mask].mean()) for arm, v in avg.items()},
                "by_seed": {
                    seed: {arm: float(v[mask].mean()) for arm, v in arms.items()}
                    for seed, arms in values.items()
                },
                "comparisons": {
                    f"{a}_minus_{b}": paired_bootstrap(
                        (avg[a] - avg[b])[mask], users[mask]
                    )
                    for a, b in comparisons
                },
            }
            for wave, mask in (
                ("tune", ev_times <= TUNE_END),
                ("late", ev_times > TUNE_END),
            )
        },
    }
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--reference", type=Path, default=R02)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    run(args.cache, args.reference, args.output, args.threads)

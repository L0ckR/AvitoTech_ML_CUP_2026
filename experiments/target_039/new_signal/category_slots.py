"""Learn within-category candidate swaps while keeping r02's category order."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np

from positive_regimes import (
    FIT_END,
    R02,
    TUNE_END,
    design,
    load_frame,
    paired_bootstrap,
    per_feed_ndcg,
    score_frame,
    standardize,
)

ARMS = ("uniform_pairs", "slot_ndcg")
ROUNDS = (1, 4, 8, 16, 32, 64, 128)


@dataclass
class Slots:
    feed: np.ndarray
    item: np.ndarray
    category: np.ndarray
    base: np.ndarray

    def __post_init__(self):
        self.anchor_order = np.lexsort((-self.base, self.category, self.feed))

    def assign(self, priority):
        ordered = np.lexsort((self.item, -priority, self.category, self.feed))
        result = np.empty_like(self.base)
        result[ordered] = self.base[self.anchor_order]
        return result

    def verify(self, ranks):
        prior = np.lexsort((-self.base, self.feed))
        after = np.lexsort((-ranks, self.feed))
        np.testing.assert_array_equal(self.feed[prior], self.feed[after])
        np.testing.assert_array_equal(self.category[prior], self.category[after])
        np.testing.assert_array_equal(self.base[prior], ranks[after])

    def comparisons(self, labels):
        order = self.anchor_order
        change = (self.feed[order][1:] != self.feed[order][:-1]) | (
            self.category[order][1:] != self.category[order][:-1]
        )
        cuts = np.flatnonzero(change) + 1
        positives, negatives = [], []
        informative = 0
        for part in np.split(order, cuts):
            positive = part[labels[part] == 1]
            negative = part[labels[part] == 0]
            if len(positive) and len(negative):
                informative += 1
                positives.append(np.repeat(positive, len(negative)))
                negatives.append(np.tile(negative, len(positive)))
        return np.concatenate(positives), np.concatenate(negatives), informative


def create_objective(
    slots, positive, negative, row_feed, group_sizes, idcg, anchor, kind
):
    within_feed_pairs = np.bincount(row_feed[positive], minlength=len(group_sizes))
    pair_feed = row_feed[positive]
    base_weight = 1.0 / within_feed_pairs[pair_feed]
    base_weight /= base_weight.mean()
    candidate_count = len(anchor)
    feed_sizes = group_sizes[row_feed]

    def evaluate(extra, _):
        live = anchor + extra
        weight = base_weight
        if kind == "slot_ndcg":
            assigned = slots.assign(live)
            discount = 1.0 / np.log2(feed_sizes - assigned + 2.0)
            weight = (
                base_weight
                * np.abs(discount[positive] - discount[negative])
                / idcg[pair_feed]
            )
            weight /= weight.mean()
        margin = live[positive] - live[negative]
        prob = 1.0 / (1.0 + np.exp(np.clip(margin, -35, 35)))
        slope = weight * prob
        curvature = slope * (1.0 - prob)
        gp = np.bincount(positive, slope, minlength=candidate_count)
        gn = np.bincount(negative, slope, minlength=candidate_count)
        hp = np.bincount(positive, curvature, minlength=candidate_count)
        hn = np.bincount(negative, curvature, minlength=candidate_count)
        return gn - gp, hp + hn

    return evaluate


def main(output, threads):
    source, nn = load_frame()
    raw = design(source, nn)
    row_group = raw["row_group"]
    times = raw["times"]
    fit, tune, late = (
        times <= FIT_END,
        (times > FIT_END) & (times <= TUNE_END),
        times > TUNE_END,
    )
    if [int(mask.sum()) for mask in (fit, tune, late)] != [7543, 2069, 4811]:
        raise ValueError("Wrong temporal split")
    fit_rows = fit[row_group]
    hold_rows = ~fit_rows
    np.testing.assert_array_equal(
        raw["exact_r02"][hold_rows],
        score_frame(
            R02 / "ensemble-validation.parquet", source.filter(hold_rows)
        ).to_numpy(),
    )
    category = source["category_id"].to_numpy()
    matrix = standardize(raw["matrix"], fit_rows).astype(np.float32)
    anchor, target = raw["anchor"], raw["candidate_labels"]
    train_x = np.ascontiguousarray(matrix[fit_rows])

    def slots_for(mask):
        feed, item = raw["keys"]
        return Slots(feed[mask], item[mask], category[mask], raw["exact_r02"][mask])

    train_slots = slots_for(fit_rows)
    fit_group = np.repeat(np.arange(fit.sum()), raw["groups"][fit])
    positives, negatives, fit_category_groups = train_slots.comparisons(
        target[fit_rows]
    )
    assert np.all(train_slots.feed[positives] == train_slots.feed[negatives])
    assert np.all(train_slots.category[positives] == train_slots.category[negatives])
    assert (target[fit_rows][positives] == 1).all() and (
        target[fit_rows][negatives] == 0
    ).all()
    print(
        json.dumps(
            {
                "stage": "ready",
                "pairs": len(positives),
                "categories_with_pairs": fit_category_groups,
            }
        ),
        flush=True,
    )

    lgb_data = lgb.Dataset(
        train_x,
        label=np.zeros(len(train_x), dtype=np.float32),
        feature_name=raw["matrix_features"],
        free_raw_data=False,
    )
    fit_aux = (
        train_slots,
        positives,
        negatives,
        fit_group,
        raw["groups"][fit],
        raw["idcg"][fit],
        anchor[fit_rows],
    )
    models = {}
    for arm in ARMS:
        params = dict(
            objective=create_objective(*fit_aux, arm),
            metric="None",
            learning_rate=0.035,
            num_leaves=15,
            min_data_in_leaf=300,
            lambda_l2=5.0,
            max_bin=63,
            force_col_wise=True,
            deterministic=True,
            seed=666,
            num_threads=threads,
            verbosity=-1,
        )
        models[arm] = lgb.train(params, lgb_data, num_boost_round=max(ROUNDS))
        print(json.dumps({"stage": "trained", "arm": arm}), flush=True)

    def held_score(model, round_count, slots, rows):
        extra = model.predict(
            matrix[rows], num_iteration=round_count, num_threads=threads
        )
        ranking = slots.assign(anchor[rows] + extra)
        slots.verify(ranking)
        return per_feed_ndcg(slots.feed, target[rows], ranking)[1]

    tune_rows = tune[row_group]
    tune_slots = slots_for(tune_rows)
    curves = {
        arm: {
            step: float(held_score(model, step, tune_slots, tune_rows).mean())
            for step in ROUNDS
        }
        for arm, model in models.items()
    }
    selected = max(
        ROUNDS, key=lambda step: np.mean([curves[arm][step] for arm in ARMS])
    )
    reports = {}
    for split, mask in (("early", tune), ("late", late)):
        rows = mask[row_group]
        slots = slots_for(rows)
        ranked_oracle = slots.assign(
            2.0 * target[rows] + anchor[rows] / (1.0 + np.abs(anchor[rows]))
        )
        slots.verify(ranked_oracle)
        base_vals = per_feed_ndcg(slots.feed, target[rows], slots.base)[1]
        upper_vals = per_feed_ndcg(slots.feed, target[rows], ranked_oracle)[1]
        if (upper_vals < base_vals - 1e-12).any():
            raise ValueError("Oracle violated the known dominance ordering")
        results = {
            arm: held_score(m, selected, slots, rows) for arm, m in models.items()
        }
        users = raw["users"][mask]
        reports[split] = {
            "ndcg": {
                "r02": float(base_vals.mean()),
                "label_oracle": float(upper_vals.mean()),
                **{arm: float(ndcg.mean()) for arm, ndcg in results.items()},
            },
            "strict_headroom_feeds": int((upper_vals > base_vals + 1e-12).sum()),
            "comparisons": {
                "oracle_vs_r02": paired_bootstrap(upper_vals - base_vals, users),
                "slot_ndcg_vs_r02": paired_bootstrap(
                    results["slot_ndcg"] - base_vals, users
                ),
                "uniform_pairs_vs_r02": paired_bootstrap(
                    results["uniform_pairs"] - base_vals, users
                ),
                "slot_ndcg_vs_uniform": paired_bootstrap(
                    results["slot_ndcg"] - results["uniform_pairs"], users
                ),
            },
        }
    result = {
        "fit_feeds": int(fit.sum()),
        "fit_candidates": len(train_x),
        "fit_pairs": len(positives),
        "fit_feed_categories_with_pairs": fit_category_groups,
        "feature_names": raw["matrix_features"],
        "common_boosting_rounds": selected,
        "curves": curves,
        "splits": reports,
    }
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    main(args.output, args.threads)

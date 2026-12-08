"""Factor the late-interaction reversal into category order, fit stage and mix."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(HERE.parent / "new_signal")]
from category_slots import Slots
from positive_regimes import (
    FIT_END,
    R02,
    TUNE_END,
    ordinal,
    paired_bootstrap,
    per_feed_ndcg,
)

RAW = Path("/tmp/avito-model-plan/real_val/impressions")
PREDICTIONS = Path(
    "/tmp/avito-fulltrain/target-039-results/late-interaction-resume-039-validation/runs"
)
REFERENCE = ROOT / "experiments/target_039/late_interaction"
KEYS = ("feed_id", "item_id")
BANDS = ((1, 1), (2, 5), (6, 10), (11, 30), (31, np.inf))


def ordered_frame(path, data, names):
    frame = pl.read_parquet(path).sort(KEYS)
    columns = [*KEYS, "target", "tuning"]
    if not frame.select(columns).equals(data.select(columns)):
        raise ValueError(f"Candidate keys, targets or waves differ in {path}")
    fields = frame.select(names)
    if not np.isfinite(fields.to_numpy()).all():
        raise ValueError(f"Nonfinite logits in {path}")
    return fields


def read():
    source = pl.scan_parquet(sorted(RAW.glob("*.parquet"))).filter(
        pl.col("timestamp") > FIT_END
    )
    metadata = (
        source.select("feed_id", "user_id", "timestamp").sort("feed_id").collect()
    )
    data = (
        source.select(
            "feed_id",
            (pl.col("timestamp") <= TUNE_END).alias("tuning"),
            "item_id",
            "category_id",
            "target",
        )
        .explode("item_id", "category_id", "target")
        .sort(KEYS)
        .collect()
    )
    waves = metadata["timestamp"].to_numpy() <= TUNE_END
    if len(data) != 662210 or [int(waves.sum()), int((~waves).sum())] != [2069, 4811]:
        raise ValueError("Wrong validation universe")
    return data, metadata, waves


def scores(data, components):
    keys = [data[k].to_numpy() for k in KEYS]
    r02 = ordered_frame(R02 / "ensemble-validation.parquet", data, ["score"])[
        "score"
    ].to_numpy()
    ranks = {"r02": r02}
    for arm in ("broad", "conditional"):
        chosen = PREDICTIONS / arm / "validation_predictions.parquet"
        raw = ordered_frame(chosen, data, ["score"])["score"].to_numpy()
        ranks[f"{arm}_selected"] = ordinal(*keys, raw)
    if components:
        frame = ordered_frame(
            components,
            data,
            [
                f"{a}_{p}"
                for a in ("broad", "conditional")
                for p in ("backbone", "interaction")
            ],
        )
        for a in ("broad", "conditional"):
            for b in ("broad", "conditional"):
                raw = (
                    frame[f"{a}_backbone"].to_numpy()
                    + frame[f"{b}_interaction"].to_numpy()
                )
                ranks[f"{a}_backbone_{b}_interaction"] = ordinal(*keys, raw)
        ranks.update(
            {
                f"{a}_backbone_only": ordinal(*keys, frame[f"{a}_backbone"].to_numpy())
                for a in ("broad", "conditional")
            }
        )
    return ranks


def by_category(data, ranks, a, b):
    feed, item = (data[key].to_numpy() for key in KEYS)
    category = data["category_id"].to_numpy()
    options = {
        f"{a}_slots_{b}_inside": Slots(feed, item, category, ranks[a]),
        f"{b}_slots_{a}_inside": Slots(feed, item, category, ranks[b]),
    }
    priority = [b, a]
    result = {}
    for (name, slots), arm in zip(options.items(), priority):
        result[name] = slots.assign(ranks[arm])
        slots.verify(result[name])
    return result


def metrics(data, meta, ranked):
    feed = data["feed_id"].to_numpy()
    target = data["target"].to_numpy()
    values = {}
    for name, ranks in ranked.items():
        who, scores = per_feed_ndcg(feed, target, ranks)
        np.testing.assert_array_equal(who, meta["feed_id"].to_numpy())
        values[name] = scores
    return values


def effects(values, a, b, early, users):
    av, bv = values[a], values[b]
    selection_a = values[f"{a}_slots_{b}_inside"]
    selection_b = values[f"{b}_slots_{a}_inside"]
    within = 0.5 * ((selection_a - av) + (bv - selection_b))
    between = 0.5 * ((selection_b - av) + (bv - selection_a))
    np.testing.assert_allclose(within + between, bv - av, atol=1e-14)
    return {
        label: {
            "within_category": paired_bootstrap(within[wave], users[wave]),
            "category_slot_order": paired_bootstrap(between[wave], users[wave]),
            "overall": paired_bootstrap((bv - av)[wave], users[wave]),
            "reference_ndcg": float(av[wave].mean()),
            "candidate_ndcg": float(bv[wave].mean()),
        }
        for label, wave in (("early", early), ("late", ~early))
    }


def fixed_composition(data, early, delta):
    feeds, starts, sizes = np.unique(
        data["feed_id"].to_numpy(), return_index=True, return_counts=True
    )
    k = np.add.reduceat(data["target"].to_numpy(), starts)
    size_type = np.digitize(sizes, [51, 120])
    strata = size_type * 2 + (k > 1)
    count = [np.bincount(strata[wave], minlength=6) for wave in (early, ~early)]
    weight = [c / len(strata[wave]) for wave, c in zip((early, ~early), count)]
    inside = [
        np.bincount(strata[wave], delta[wave], minlength=6) / n
        for wave, n in zip((early, ~early), count)
    ]
    composition = np.dot(weight[1] - weight[0], 0.5 * (inside[0] + inside[1]))
    differential = np.dot(0.5 * (weight[0] + weight[1]), inside[1] - inside[0])
    np.testing.assert_allclose(
        composition + differential,
        delta[~early].mean() - delta[early].mean(),
        atol=1e-14,
    )
    return {
        "strata": [
            "short_single",
            "short_multi",
            "mid_single",
            "mid_multi",
            "long_single",
            "long_multi",
        ],
        "counts_early_late": [n.tolist() for n in count],
        "effects_early_late": [x.tolist() for x in inside],
        "composition_component": float(composition),
        "within_stratum_component": float(differential),
        "early_reweighted_to_late": float(np.dot(weight[1], inside[0])),
        "late_reweighted_to_early": float(np.dot(weight[0], inside[1])),
    }


def by_position_band(data, ranks, early, users):
    feed = data["feed_id"].to_numpy()
    _, starts, counts = np.unique(feed, return_index=True, return_counts=True)
    k = np.add.reduceat(data["target"].to_numpy().astype(np.float64), starts).astype(
        int
    )
    idcg = np.cumsum(1.0 / np.log2(np.arange(k.max()) + 2.0))[k - 1]
    contribution = {}
    for a in ("broad_selected", "conditional_selected"):
        place = np.repeat(counts, counts) - ranks[a] + 1.0
        value = (
            data["target"].to_numpy() / np.log2(place + 1.0) / np.repeat(idcg, counts)
        )
        contribution[a] = [
            np.add.reduceat(value * ((place >= left) & (place <= right)), starts)
            for left, right in BANDS
        ]
    difference = [
        b - a
        for a, b in zip(
            contribution["broad_selected"], contribution["conditional_selected"]
        )
    ]
    return {
        name: {
            f"{int(l)}_{int(r) if np.isfinite(r) else 'last'}": paired_bootstrap(
                effect[wave], users[wave], count=5000
            )
            for (l, r), effect in zip(BANDS, difference)
        }
        for name, wave in (("early", early), ("late", ~early))
    }


def wave_contrasts(effects, early, users, count=5000, seed=20261117):
    """Resample whole users and share each draw across stages and waves."""
    inverse = np.unique(users, return_inverse=True)[1]
    n_users = int(inverse.max()) + 1
    waves = (early, ~early)
    effects = np.stack(list(effects.values()))
    sizes = np.stack([np.bincount(inverse[wave], minlength=n_users) for wave in waves])
    sums = np.stack(
        [
            [
                np.bincount(inverse[wave], weights=delta[wave], minlength=n_users)
                for delta in effects
            ]
            for wave in waves
        ]
    )
    rng = np.random.default_rng(seed)
    samples = np.empty((count, len(effects)))
    for i in range(count):
        picked = rng.integers(n_users, size=n_users)
        mean = sums[:, :, picked].sum(axis=2) / sizes[:, picked].sum(axis=1)[:, None]
        samples[i] = mean[1] - mean[0]
    return (
        effects[:, ~early].mean(axis=1) - effects[:, early].mean(axis=1),
        np.quantile(samples, [0.025, 0.975], axis=0).T,
    )


def run(output, components):
    data, meta, early = read()
    ranks = scores(data, components)
    ranks.update(by_category(data, ranks, "broad_selected", "conditional_selected"))
    production_pair = (
        "broad_backbone_broad_interaction",
        "conditional_backbone_conditional_interaction",
    )
    if components:
        ranks.update(by_category(data, ranks, *production_pair))
    values = metrics(data, meta, ranks)
    ids = meta["user_id"].to_numpy()
    cluster = np.where(ids > 0, ids, -meta["feed_id"].to_numpy().astype(np.int64) - 1)
    selected = effects(values, "broad_selected", "conditional_selected", early, cluster)
    archived = json.loads((REFERENCE / "comparison.json").read_text())
    for label in ("early", "late"):
        split = "tuning" if label == "early" else "late"
        old = archived["evaluation"][split]["single_conditional_vs_broad"]["delta_ndcg"]
        np.testing.assert_allclose(
            selected[label]["overall"]["delta_ndcg"], old, atol=1e-12, rtol=0
        )
    delta = values["conditional_selected"] - values["broad_selected"]
    report = {
        "selected": selected,
        "label_count_and_feed_size": fixed_composition(data, early, delta),
        "selected_delta_by_rank_band": by_position_band(data, ranks, early, cluster),
    }
    phases = {"selected": delta}
    if components:
        report["matched_epoch0"] = effects(values, *production_pair, early, cluster)
        report["epoch0_by_component"] = {}
        report["selection_minus_epoch0"] = {}
        b0, c0 = production_pair
        bx, cx = (
            "broad_backbone_conditional_interaction",
            "conditional_backbone_broad_interaction",
        )
        interaction = 0.5 * ((values[bx] - values[b0]) + (values[c0] - values[cx]))
        backbone = 0.5 * ((values[cx] - values[b0]) + (values[c0] - values[bx]))
        d0 = values[c0] - values[b0]
        phases.update(matched_epoch0=d0, selection_minus_epoch0=delta - d0)
        np.testing.assert_allclose(backbone + interaction, d0, atol=1e-14, rtol=0)
        for name, wave in (("early", early), ("late", ~early)):
            report["epoch0_by_component"][name] = {
                "interaction": paired_bootstrap(interaction[wave], cluster[wave]),
                "backbone": paired_bootstrap(backbone[wave], cluster[wave]),
                "epoch0_nDCG": {
                    key: float(values[key][wave].mean()) for key in (b0, c0, bx, cx)
                },
            }
            report["selection_minus_epoch0"][name] = {
                "paired": paired_bootstrap((delta - d0)[wave], cluster[wave]),
                "broad": paired_bootstrap(
                    (values["broad_selected"] - values[b0])[wave], cluster[wave]
                ),
                "conditional": paired_bootstrap(
                    (values["conditional_selected"] - values[c0])[wave], cluster[wave]
                ),
            }
    difference, intervals = wave_contrasts(phases, early, cluster)
    report["late_minus_early"] = {
        name: {"delta_ndcg": float(point), "ci95": interval.tolist()}
        for name, point, interval in zip(phases, difference, intervals)
    }
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epoch-zero", type=Path)
    args = parser.parse_args()
    run(args.output, args.epoch_zero)

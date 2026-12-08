"""Evaluate both training losses with independent frozen OOF blends on the full official slates."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import digest
from ..all_shards_boost.evaluate import blend, measure, raw_inputs
from ..all_shards_boost.stage import WORK as CACHE
from ..choice_expert.evaluate import (
    FIT_END,
    TUNE_END,
    centered,
    components,
    ranked_metrics,
)
from ..exact_covisits.recent.release import depths

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-full-list-sampling")
ARMS = ("naive", "importance")


def apply_blend(base, source, feed, coefficients):
    start, size = components(feed)
    centered_source = centered(source.astype(np.float64), start, size)
    design = np.column_stack(
        (base.astype(np.float64), centered_source / coefficients["scale"][0])
    )
    return (design @ np.asarray(coefficients["coef"])).astype(np.float32)


def checked_predictions(arm, split, expected_rows):
    path = WORK / f"{arm}-{split}.npy"
    values = np.load(path)
    assert values.ndim == 1 and len(values) == expected_rows, (path, values.shape)
    assert values.dtype == np.float32 and np.isfinite(values).all(), (
        path,
        values.dtype,
    )
    return values, digest(path)


def key_check(frame, split):
    keyfile = CACHE / split / "feed.npy"
    itemfile = CACHE / split / "item.npy"
    offsets = np.load(CACHE / split / "offsets.npy")
    feed = np.repeat(np.load(keyfile), np.diff(offsets))
    item = np.load(itemfile)
    assert np.array_equal(feed, frame["feed_id"].to_numpy())
    assert np.array_equal(item, frame["item_id"].to_numpy())
    return dict(
        feeds=len(offsets) - 1,
        rows=len(item),
        feed_sha256=digest(keyfile),
        item_sha256=digest(itemfile),
    )


def pairwise(new, prior, feed, item, target):
    new_ndcg, new_top = ranked_metrics(new, feed, item, target)
    old_ndcg, old_top = ranked_metrics(prior, feed, item, target)
    better = new_ndcg - old_ndcg
    new_rank = depths(new.astype(np.float32), feed, item, target)
    old_rank = depths(prior.astype(np.float32), feed, item, target)
    positive = target > 0
    return dict(
        full_ndcg_delta=float(better.mean()),
        first_fixed=int(np.count_nonzero(target[new_top] > target[old_top])),
        first_lost=int(np.count_nonzero(target[new_top] < target[old_top])),
        first_changed=int(np.count_nonzero(new_top != old_top)),
        feeds_helped=int((better > 1e-12).sum()),
        feeds_harmed=int((better < -1e-12).sum()),
        deep_positives_before=int(np.count_nonzero((old_rank > 30) & positive)),
        deep_to_top10=int(
            np.count_nonzero((old_rank > 30) & (new_rank <= 10) & positive)
        ),
        top10_to_deep=int(
            np.count_nonzero((old_rank <= 10) & (new_rank > 30) & positive)
        ),
        deep_to_top30=int(
            np.count_nonzero((old_rank > 30) & (new_rank <= 30) & positive)
        ),
        top30_to_deep=int(
            np.count_nonzero((old_rank <= 30) & (new_rank > 30) & positive)
        ),
    )


def main():
    raw, fit, base, _ = raw_inputs()
    keys = key_check(raw, "val")
    f, i, y, t, u = [
        raw[k].to_numpy()
        for k in ["feed_id", "item_id", "target", "timestamp", "user_id"]
    ]
    assert np.unique(f[fit]).size == 7533
    assert (
        t[fit].max() <= FIT_END
        and not np.intersect1d(u[fit & (u > 0)], u[(t > FIT_END) & (u > 0)]).size
    )
    scores = {}
    input_hashes = {}
    weights = {}
    for arm in ARMS:
        score, input_hashes[arm] = checked_predictions(arm, "val", len(raw))
        source_key = arm + "_standalone"
        mix_key = arm + "_blend"
        scores[source_key] = score
        scores[mix_key], weights[arm] = blend(base, score, y, f, fit)
        np.testing.assert_array_equal(
            scores[mix_key], apply_blend(base, score, f, weights[arm])
        )
    main_waves = measure(raw, base, scores)
    all_scores = dict(scores, incumbent=base)
    contrasts = [
        ("importance_blend", "incumbent"),
        ("naive_blend", "incumbent"),
        ("importance_blend", "naive_blend"),
        ("importance_standalone", "naive_standalone"),
    ]
    detailed = {}
    for w, mask in [("early", (t > FIT_END) & (t <= TUNE_END)), ("late", t > TUNE_END)]:
        detailed[w] = {}
        for a, b in contrasts:
            row = pairwise(
                all_scores[a][mask], all_scores[b][mask], f[mask], i[mask], y[mask]
            )
            after = main_waves[w]["scores"][a]["ndcg"]
            before = (
                main_waves[w]["base"]
                if b == "incumbent"
                else main_waves[w]["scores"][b]["ndcg"]
            )
            np.testing.assert_allclose(
                row["full_ndcg_delta"], after - before, atol=1e-12, rtol=0
            )
            detailed[w][a + "_vs_" + b] = row
    better_than_both = all(
        detailed[w]["importance_blend_vs_incumbent"]["full_ndcg_delta"] > 0
        and detailed[w]["importance_blend_vs_naive_blend"]["full_ndcg_delta"] > 0
        for w in ("early", "late")
    )
    result = dict(
        keys=keys,
        source_prediction_sha256=input_hashes,
        calibration_feeds=7533,
        coefficients=weights,
        waves=main_waves,
        paired=detailed,
        importance_wins_both=better_than_both,
    )
    (HERE / "evaluation.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(
        {
            w: {k: v["full_ndcg_delta"] for k, v in r.items()}
            for w, r in detailed.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    main()

"""Estimate the value of choosing whole rankings using only pre-impression information."""
import json

import numpy as np
import polars as pl

from .data import HERE, SUP, WORK
from .evaluate import PRIOR, FIT_END, TUNE_END, arrays, components, combine, official_scorer, ranked_metrics
from ..organic_choices.evaluate import baselines


def describe(baseline, expert, items, categories, support, history):
    ranks = []
    features = [np.log1p(len(items)), history, np.mean(support),
                np.max(np.unique(categories, return_counts=True)[1]) / len(items)]
    for score in (baseline, expert):
        order = np.lexsort((items, -score))
        scale = max(1e-4, float(score.std()))
        top = order[:10]
        features.extend([(score[top[0]] - score[top[-1]]) / scale,
                         (score[top[0]] - score[order[min(1, len(order) - 1)]]) / scale,
                         np.mean(support[top]), np.mean(categories[top] == categories[top[0]])])
        ranks.append(order)
    first, second = ranks
    depth = min(10, len(first))
    features += [len(np.intersect1d(first[:depth], second[:depth])) / depth,
                 float(first[0] == second[0]),
                 float(categories[first[0]] == categories[second[0]]),
                 np.flatnonzero(second == first[0])[0] / len(items),
                 np.flatnonzero(first == second[0])[0] / len(items)]
    return features


def estimate(features, fit, gain):
    mean, scale = features[fit].mean(0), features[fit].std(0).clip(1e-6)
    matrix = np.clip((features - mean) / scale, -6, 6)
    offset = matrix[fit].mean(0)
    matrix -= offset
    design = matrix[fit]
    penalty = .05 * len(design) * np.eye(design.shape[1])
    coef = np.linalg.solve(design.T @ design + penalty, design.T @ (gain - gain.mean()))
    return matrix @ coef + gain.mean()


def main():
    raw, _, _, _, _ = baselines()
    keys, old, recent = arrays("val")
    f, i, t, y = [raw[k].to_numpy() for k in ("feed_id", "item_id", "timestamp", "target")]
    assert keys.cast(raw.select("feed_id", "item_id").schema).equals(raw.select("feed_id", "item_id"))
    with np.load(PRIOR / "prep.npz") as prior:
        assert np.array_equal(f, prior["f"]) and np.array_equal(i, prior["i"])
        baseline, fit_rows = prior["b"], prior["prior"]
    expert = np.load(WORK / "adapt-own-real-val.npy")[:, 0]
    sham_expert = np.load(WORK / "adapt-own-sham-val.npy")[:, 0]
    blend, weights = combine(baseline.astype(float), [expert], y, fit_rows, f)
    sham_blend, _ = combine(baseline.astype(float), [sham_expert], y, fit_rows, f)
    start, size = components(f)
    fit = fit_rows[start]
    assert fit.sum() == 2524 and np.array_equal(fit_rows, np.repeat(fit, size))
    np.testing.assert_array_equal(f[start], np.load(SUP / "val/feed.npy"))
    np.testing.assert_array_equal(i, np.load(SUP / "val/item.npy"))
    cat = np.load(SUP / "val/cat.npy")
    history = (np.load(WORK / "val-history.npy") > 0).sum(1)
    supported = (old > 0) | (recent > 0)
    descriptors = []
    for j, (a, n) in enumerate(zip(start, size)):
        sl = slice(a, a + n)
        descriptors.append(describe(baseline[sl], expert[sl], i[sl], cat[sl], supported[sl], history[j]))
    x = np.asarray(descriptors)
    b, bt = ranked_metrics(baseline, f, i, y)
    e, et = ranked_metrics(expert, f, i, y)
    mix, _ = ranked_metrics(blend, f, i, y)
    sham, _ = ranked_metrics(sham_expert, f, i, y)
    sham_mix, _ = ranked_metrics(sham_blend, f, i, y)
    gain = e - b
    matched = np.digitize(size[fit], [25, 50, 85, 119], right=True)
    original = gain[fit]
    shuffled = original.copy()
    rng = np.random.default_rng(64787)
    for group in np.unique(matched):
        mask = matched == group
        shuffled[mask] = rng.permutation(shuffled[mask])
    predictions = {name: estimate(x, fit, v) for name, v in (("actual", original), ("shuffled", shuffled))}
    out = {}
    judge = official_scorer()
    for wave, mask in (("early", (t[start] > FIT_END) & (t[start] <= TUNE_END)),
                       ("late", t[start] > TUNE_END)):
        rows = np.repeat(mask, size)
        assert not (mask & fit).any()
        info = dict(feeds=int(mask.sum()), baseline=float(b[mask].mean()), expert=float(e[mask].mean()),
                    expert_oracle_delta=float(np.maximum(gain[mask], 0).mean()),
                    blend_oracle_delta=float(np.maximum((mix-b)[mask], 0).mean()),
                    shuffled_expert_oracle_delta=float(np.maximum((sham-b)[mask], 0).mean()),
                    shuffled_blend_oracle_delta=float(np.maximum((sham_mix-b)[mask], 0).mean()))
        for name, prediction in predictions.items():
            use = prediction > 0
            action = use & mask
            delta = np.where(use, gain, 0)
            score = np.where(np.repeat(use, size)[rows], expert[rows], baseline[rows])
            official = judge(pl.DataFrame(dict(feed_id=f[rows], target=y[rows], score=score)))["ndcg"]
            assert abs(official - (b + delta)[mask].mean()) < 1e-12
            info[name] = dict(switched=int(action.sum()), delta=float(delta[mask].mean()),
                              feeds_helped=int((action & (gain>1e-12)).sum()),
                              feeds_harmed=int((action & (gain< -1e-12)).sum()),
                              first_fixed=int((action & (y[et]>0) & (y[bt]==0)).sum()),
                              first_lost=int((action & (y[et]==0) & (y[bt]>0)).sum()))
        out[wave] = info
    print(json.dumps(out, indent=2), flush=True)
    (HERE / "switch-results.json").write_text(json.dumps(dict(fit_feeds=int(fit.sum()), blend_weights=weights,
                                                              waves=out), indent=2) + "\n")


if __name__ == "__main__":
    main()

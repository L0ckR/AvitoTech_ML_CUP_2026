"""Two exact label-informed ceilings for witnesses already present in the submitted two-period ensemble."""

import json
from pathlib import Path
import numpy as np
import polars as pl
from ..release import arrays, apply, HERE as PREVIOUS
from ...bridge.evaluate import strict_oracle
from ....organic_choices.evaluate import baselines
from ....choice_expert.evaluate import (
    components,
    ranked_metrics,
    official_scorer,
    FIT_END,
    TUNE_END,
)

HERE = Path(__file__).resolve().parent
GAP = 0.39 - float(
    json.loads((PREVIOUS / "public-result.json").read_text())["public_ndcg"]
)


def sweep(s, y, item, w):
    """Advance the covered list from entirely last to entirely first without changing either internal order."""
    candidates = len(s)
    d = 1 / np.log2(np.arange(candidates) + 2)
    order = lambda bonus: np.lexsort((item, y, -(s + bonus * w)))
    if y.sum() == 0:
        return 1.0, 0.0, order(0.0)
    normal = np.sum(d[: int(y.sum())])
    ndcg = lambda o: float(y[o] @ d / normal)
    base_order = order(0.0)
    base = ndcg(base_order)
    left = base_order[w[base_order]]
    right = base_order[~w[base_order]]
    if not len(left) or not len(right):
        return base, 0.0, base_order
    bottom = ndcg(np.r_[right, left])
    top = ndcg(np.r_[left, right])
    xy = np.argwhere(y[left, None] != y[right][None, :])
    if not len(xy):
        return base, 0.0, base_order
    i, j = xy.T
    delta = (
        (y[left[i]].astype(float) - y[right[j]]) * (d[i + j] - d[i + j + 1]) / normal
    )
    gaps = s[right[j]] - s[left[i]]
    ix = np.argsort(gaps, kind="stable")
    gaps = gaps[ix]
    delta = delta[ix]
    g = np.r_[0, 1 + np.flatnonzero(gaps[1:] != gaps[:-1])]
    thresholds = gaps[g]
    # Negatives precede positives at exact ties. Such a tied point cannot improve on either neighboring open interval.
    values = np.r_[bottom, bottom + np.cumsum(np.add.reduceat(delta, g))]
    assert abs(top - values[-1]) < 1e-11
    k = int(np.argmax(values))
    if values[k] <= base + 5e-14:
        return base, 0.0, base_order
    if k == 0:
        b = float(thresholds[0] - 1.0)
    elif k == len(thresholds):
        b = float(thresholds[-1] + 1.0)
    else:
        b = float((thresholds[k - 1] + thresholds[k]) * 0.5)
    perm = order(b)
    v = ndcg(perm)
    assert abs(v - values[k]) < 1e-11
    return v, b, perm


def brute(s, y, item, w):
    if y.sum() == 0:
        return 1.0
    if not w.any() or w.all():
        bounds = np.array([0.0])
    else:
        d = np.unique((s[~w, None] - s[w][None, :]).ravel())
        bounds = np.r_[d[0] - 1, d, (d[1:] + d[:-1]) * 0.5, d[-1] + 1.0, 0.0]
    disc = 1 / np.log2(np.arange(len(y)) + 2)
    norm = np.sum(disc[: int(y.sum())])
    return max(
        float(y[np.lexsort((item, y, -(s + self_shift * w)))] @ disc / norm)
        for self_shift in bounds
    )


def wave(f, i, y, s, w, expected):
    ref, _ = ranked_metrics(s, f, i, y)
    st, n = components(f)
    np.testing.assert_allclose(ref.mean(), expected, rtol=0, atol=1e-12)
    common = np.empty(len(st))
    signed = np.zeros(len(st))
    oracle_score = np.empty(len(y), "f4")
    rng = np.random.default_rng(52189)
    short = np.flatnonzero((n >= 4) & (n <= 35) & np.logical_or.reduceat(w, st))
    checks = set(rng.choice(short, min(len(short), 64), replace=False).tolist())
    for j, (a, k) in enumerate(zip(st, n)):
        loc = slice(a, a + k)
        orig = s[loc].astype(float)
        order_score, shift, permutation = sweep(orig, y[loc], i[loc], w[loc])
        common[j] = order_score
        signed[j] = shift
        oracle_score[a + permutation] = np.arange(k, 0, -1)
        if j in checks:
            np.testing.assert_allclose(
                order_score, brute(orig, y[loc], i[loc], w[loc]), rtol=0, atol=2e-12
            )
    separate = strict_oracle(y, f, i, s, w)["unrestricted"]
    assert np.all(separate >= common - 1e-11) and np.all(common >= ref - 1e-11)
    confirm = lambda z: official_scorer()(
        pl.DataFrame({"feed_id": f, "target": y, "score": z})
    )["ndcg"]
    np.testing.assert_allclose(confirm(oracle_score), common.mean(), atol=1e-12, rtol=0)
    separate_scores = s.copy()
    separate_scores[w & (y > 0)] = s.max() + 10
    separate_scores[w & (y == 0)] = s.min() - 10
    np.testing.assert_allclose(
        confirm(separate_scores), separate.mean(), atol=1e-12, rtol=0
    )
    counts = np.add.reduceat(y.astype("i4"), st)
    cov = np.add.reduceat(w.astype("i4"), st)
    hit = np.add.reduceat((w & (y > 0)).astype("i4"), st)
    out = {}
    for label, mask in [
        ("all", n > 0),
        ("1_50", n <= 50),
        ("51_119", (n >= 51) & (n < 120)),
        ("120plus", n >= 120),
    ]:
        result = dict(
            feeds=int(mask.sum()),
            rows=int(n[mask].sum()),
            positives=int(counts[mask].sum()),
            covered_feeds=int((cov[mask] > 0).sum()),
            covered_candidates=int(cov[mask].sum()),
            covered_positives=int(hit[mask].sum()),
            feeds_with_covered_positive=int((hit[mask] > 0).sum()),
            feed_coverage=float((cov[mask] > 0).mean()),
            positive_coverage=float(hit[mask].sum() / counts[mask].sum()),
            current=float(ref[mask].mean()),
        )
        for key, z in [("common_shift", common), ("individual", separate)]:
            gain = z[mask] - ref[mask]
            result[key] = dict(
                ndcg=float(z[mask].mean()),
                mean_gain=float(gain.mean()),
                contribution_all_feeds=float(gain.sum() / len(n)),
                improvement_feeds=int((gain > 1e-11).sum()),
                gain_to_target_gap=float(gain.mean() / GAP),
                fraction_oracle_gain_needed_for_target=float(GAP / gain.mean())
                if gain.mean() > 0
                else None,
            )
        out[label] = result
    return dict(
        segments=out,
        small_feeds_exhaustively_checked=len(checks),
        feeds_with_positive_optimal_shift=int((signed > 0).sum()),
        feeds_with_negative_optimal_shift=int((signed < 0).sum()),
        feeds_with_zero_already_optimal=int((signed == 0).sum()),
    )


def main():
    k, o, r = arrays("val")
    raw, _, _, base, _ = baselines()
    assert k.cast(raw.select("feed_id", "item_id").schema).equals(
        raw.select("feed_id", "item_id")
    )
    f, i, t, y = [
        raw[x].to_numpy() for x in ["feed_id", "item_id", "timestamp", "target"]
    ]
    cfg = json.loads((PREVIOUS / "submission.json").read_text())
    s = apply(base["choice_release"], o, r, f, cfg["calibration"])
    w = o | r
    receipt = json.loads((PREVIOUS / "results.json").read_text())["waves"]
    out = {}
    for name, mask in [
        ("early", (t > FIT_END) & (t <= TUNE_END)),
        ("late", t > TUNE_END),
    ]:
        out[name] = wave(
            f[mask],
            i[mask],
            y[mask],
            s[mask],
            w[mask],
            receipt[name]["versus_base"]["two_weights"]["ndcg"],
        )
        zz = out[name]["segments"]["all"]
        print(name, zz, flush=True)
    (HERE / "results.json").write_text(
        json.dumps(
            dict(submitted_public=0.3727161009, gap_to_039=GAP, waves=out), indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    main()

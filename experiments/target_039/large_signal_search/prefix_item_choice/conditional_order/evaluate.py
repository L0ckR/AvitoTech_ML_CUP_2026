"""Fit the registered conditional-order residual using only its designated pre-wave calibration."""

import numpy as np
from .generate import HERE, WORK, SOURCE, SUP, PHASES, write, digest
from ..evaluate import PRIOR, real_pairs
from ...balanced_topic_trials.stage import current
from ...organic_choices.evaluate import baselines
from ...cross_category_audience.evaluate import combine
from ...all_shards_boost.evaluate import measure
from ...choice_expert.evaluate import (
    components,
    centered,
    FIT_END,
    TUNE_END,
    ranked_metrics,
)


def movement(actual, reference, f, items, y):
    first, top = ranked_metrics(actual, f, items, y)
    second, prev = ranked_metrics(reference, f, items, y)
    return dict(
        delta=float(np.mean(first - second)),
        ndcg=float(first.mean()),
        first_fixed=int(((y[top] > 0) & (y[prev] == 0)).sum()),
        first_lost=int(((y[top] == 0) & (y[prev] > 0)).sum()),
        improved=int((first > second + 1e-12).sum()),
        worsened=int((first < second - 1e-12).sum()),
    )


def conditional_statistics(sim, mask, f, y):
    # Equal feed weight within each label. Counts are within each candidate's own permutation distribution.
    ss = sim[mask]
    ff = f[mask]
    yy = y[mask]
    st, n = components(ff)
    actual = ss[:, 0]
    sh = ss[:, 1]
    ref = ss[:, 2:]
    result = {}
    for key, col in [("ordered", actual), ("sham", sh)]:
        ecdf = ((col[:, None] > ref) + 0.5 * (col[:, None] == ref)).mean(1)
        high = ecdf >= 0.9
        diag = {}
        for tag, label in [("positive", yy > 0), ("negative", yy == 0)]:
            nn = np.add.reduceat(label.astype("i4"), st)
            ok = nn > 0
            diag[tag] = dict(
                median_conditional_percentile=float(np.median(ecdf[label])),
                feed_mean_percentile=float(
                    (np.add.reduceat(ecdf * label, st)[ok] / nn[ok]).mean()
                ),
                feed_mean_fraction_at_or_above_p90=float(
                    (np.add.reduceat(high & label, st)[ok] / nn[ok]).mean()
                ),
            )
        result[key] = diag
    return result


def main():
    raw, allowed, _, _, _ = baselines()
    keys, base = current()
    f, i, y, t, u = [
        raw[k].to_numpy()
        for k in ["feed_id", "item_id", "target", "timestamp", "user_id"]
    ]
    assert keys.equals(raw.select("feed_id", "item_id"))
    n = np.load(SUP / "val/size.npy")
    ids = np.load(SUP / "val/feed.npy")
    for current_, expected in [
        (f, np.repeat(ids, n)),
        (i, np.load(SUP / "val/item.npy")),
        (y, np.load(SUP / "val/target.npy")),
    ]:
        np.testing.assert_array_equal(current_, expected)
    priorfile = PRIOR / "prep.npz"
    with np.load(priorfile) as z:
        np.testing.assert_array_equal(f, z["f"])
        np.testing.assert_array_equal(i, z["i"])
        protected = z["b"]
        prior = z["prior"]
    st, sizes = components(f)
    cutoff = np.sort(t[st][allowed[st]])[allowed[st].sum() * 2 // 3]
    np.testing.assert_array_equal(prior, allowed & (t >= cutoff))
    protected_fit = allowed & (t < cutoff) & ~np.isin(u, u[prior & (u > 0)])
    outer = t > FIT_END
    assert (
        int(prior[st].sum()) == 2524
        and int(protected_fit[st].sum()) == 5006
        and int(allowed[st].sum()) == 7533
    )
    assert (
        np.max(t[protected_fit])
        < np.min(t[prior])
        <= np.max(t[prior])
        < np.min(t[outer])
    )
    assert not np.intersect1d(u[protected_fit & (u > 0)], u[prior & (u > 0)]).size
    assert not np.intersect1d(u[prior & (u > 0)], u[outer & (u > 0)]).size
    np.testing.assert_array_equal(protected[outer], base[outer])
    code = np.load(SOURCE / "val-codes.npy")[np.load(SOURCE / "val-candidate.npy")]
    results = {}
    for phase in PHASES:
        sig = np.load(WORK / f"{phase}-signals.npy", mmap_mode="r")
        sim = np.load(WORK / f"{phase}-cosines.npy", mmap_mode="r")
        inc = protected if phase == "adapt" else base
        cal = prior if phase == "adapt" else allowed
        sc = {}
        co = {}
        for name, col in [("real", 0), ("sham", 1)]:
            sc[name], co[name] = combine(inc.astype(float), [sig[:, col]], y, cal, f)
        # Keep even the real branch's scale fixed in the placebo-weight and all-16 replays.
        w = co["real"]
        mu = w["coef"]
        sd = w["scale"][0]

        def frozen(col):
            return (
                mu[0] * inc.astype(float)
                + mu[1] * centered(sig[:, col].astype(float), st, sizes) / sd
            ).astype("f4")

        np.testing.assert_array_equal(sc["real"], frozen(0))
        sc["sham_same_weight"] = frozen(1)
        sc["all16_same_weight"] = frozen(2)
        waves = measure(raw, base, sc)
        for name, mask in [("early", outer & (t <= TUNE_END)), ("late", t > TUNE_END)]:
            row = waves[name]
            ff, ii, yy = [a[mask] for a in (f, i, y)]
            row["paired"] = {
                k: movement(sc["real"][mask], v[mask], ff, ii, yy)
                for k, v in {
                    "public": base,
                    "sham": sc["sham"],
                    "sham_same_weight": sc["sham_same_weight"],
                }.items()
            }
            row["conditional"] = conditional_statistics(sim, mask, f, y)
            row["real_pairs"] = real_pairs(
                mask,
                raw,
                code,
                base,
                dict(
                    actual_raw=sig[:, 0],
                    sham_raw=sig[:, 1],
                    public=base,
                    real=sc["real"],
                    sham=sc["sham"],
                ),
            )
            print(
                phase,
                name,
                {k: round(v["delta"], 7) for k, v in row["paired"].items()},
                flush=True,
            )
        results[phase] = dict(
            calibration=dict(
                feeds=int(cal[st].sum()),
                timestamp_range=[int(t[cal].min()), int(t[cal].max())],
                weights=co,
            ),
            waves=waves,
        )
    write(
        HERE / "results.json",
        dict(
            protected_prep_sha256=digest(priorfile),
            future_rows=int(outer.sum()),
            phases=results,
        ),
    )


if __name__ == "__main__":
    main()

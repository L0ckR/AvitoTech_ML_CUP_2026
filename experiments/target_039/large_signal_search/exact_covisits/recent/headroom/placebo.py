"""Compare attainable per-slate shifts to equally sized, rank-matched random groups."""
import json

import numpy as np
from .measure import HERE, PREVIOUS, arrays, apply, baselines, components, sweep
from ....choice_expert.evaluate import FIT_END, TUNE_END, ranked_metrics


def permute_membership(f, items, s, witness, seed):
    starts, sizes = components(f)
    rank_order = np.lexsort((items, -s, f))
    rank = np.empty_like(rank_order)
    rank[rank_order] = np.arange(len(f)) - np.repeat(starts, sizes)
    decile = 10 * rank // np.repeat(sizes, sizes)
    strata = np.lexsort((items, decile, f))
    shuffled = np.lexsort((np.random.default_rng(seed).random(len(f)), decile, f))
    assert np.array_equal(decile[strata], decile[shuffled]) and np.array_equal(f[strata], f[shuffled])
    result = np.empty_like(witness)
    result[shuffled] = witness[strata]
    return result


def mean_ceiling(s, y, items, starts, sizes, flags, before):
    value = []
    for k, n in zip(starts, sizes):
        seg = slice(k, k+n)
        gain = sweep(s[seg], y[seg], items[seg], flags[seg])[0]
        value.append(gain)
    return float(np.mean(np.asarray(value)-before))


def main():
    keys, old, recent = arrays("val")
    raw, _, _, model, _ = baselines()
    assert keys.cast(raw.select("feed_id", "item_id").schema).equals(raw.select("feed_id", "item_id"))
    f, items, t, y = [raw[k].to_numpy() for k in ("feed_id", "item_id", "timestamp", "target")]
    cfg = json.loads((PREVIOUS / "submission.json").read_text())
    score = apply(model["choice_release"], old, recent, f, cfg["calibration"]).astype(float)
    flags = old | recent
    fixed = json.loads((HERE / "results.json").read_text())["waves"]
    out = {}
    for wave, use in (("early", (t > FIT_END) & (t <= TUNE_END)), ("late", t > TUNE_END)):
        ff, ii, yy, ss, actual = (a[use] for a in (f, items, y, score, flags))
        starts, sizes = components(ff)
        nd = ranked_metrics(ss, ff, ii, yy)[0]
        measured = mean_ceiling(ss, yy, ii, starts, sizes, actual, nd)
        expected = fixed[wave]["segments"]["all"]["common_shift"]["mean_gain"]
        np.testing.assert_allclose(measured, expected, atol=1e-12, rtol=0)
        controls = []
        for seed in (5971, 13219, 47291, 72973, 91807, 129419):
            fake = permute_membership(ff, ii, ss, actual, seed)
            val = mean_ceiling(ss, yy, ii, starts, sizes, fake, nd)
            controls.append(dict(seed=seed, ceiling=val, candidates_reassigned=int(np.sum(actual!=fake))))
        vals = [c["ceiling"] for c in controls]
        out[wave] = dict(actual=measured, placebo_mean=float(np.mean(vals)),
                         excess_over_placebo=float(measured-np.mean(vals)), placebo=controls)
    (HERE / "placebo.json").write_text(json.dumps(out, indent=2) + "\n")
    print({w: (r["actual"], r["placebo_mean"]) for w,r in out.items()})


if __name__ == "__main__":
    main()

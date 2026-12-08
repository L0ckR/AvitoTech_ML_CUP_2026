"""Bound Public NDCG change across the two exact submission artifacts."""
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize_scalar

from experiments.neural_fulltrain_20261117.compare import digest, paired_bootstrap
from experiments.target_039.large_signal_search.choice_expert.evaluate import (
    BINS, FIT_END, TUNE_END, components, official_scorer, ranked_metrics, transfer,
)
from experiments.target_039.large_signal_search.exact_covisits.bridge.test_bound import (
    DISCOUNT, IDCG, PUBLIC_LAST, envelope, exhaustive_check, per_feed, ranks,
)
from experiments.target_039.large_signal_search.exact_covisits.recent.evaluate import arrays
from experiments.target_039.large_signal_search.exact_covisits.recent.release import OUT, apply
from experiments.target_039.large_signal_search.exact_covisits.release.features import TEMPLATE, TEST
from experiments.target_039.large_signal_search.organic_choices.evaluate import baselines

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
NEW_RECEIPT = OUT.parent / "submission.json"
OLD_RECEIPT = ROOT / "experiments/target_039/position_permutation/refit/gate120/public-result.json"
KEYS = ["feed_id", "item_id"]
GOAL = 0.39
SEED = 351735


def tie_bounds(rank, blocks, other=None):
    low = rank.copy()
    high = rank.copy()
    affected = set()
    for key, where in blocks.items():
        if other is None or key not in other:
            low[where], high[where] = key[:2]
            affected.update(where.tolist())
    return low, high, affected


def compare(old, new, item, starts, n):
    """Use exact block enumeration, with componentwise bounds for larger ties."""
    bounds = np.zeros((len(starts), 2), dtype=float)
    outer = bounds.copy()
    fields = np.zeros((len(starts), 6), dtype=np.int32)
    for q, (a, size) in enumerate(zip(starts, n)):
        s = slice(a, a + size)
        o0, r0, b0 = ranks(old[s], item[s])
        o1, r1, b1 = ranks(new[s], item[s])
        lo0, hi0, d0 = tie_bounds(r0, b0, b1)
        lo1, hi1, d1 = tie_bounds(r1, b1, b0)
        affected = len(d0 | d1)
        if affected <= 16:
            bounds[q], outer[q], _, *_ = per_feed(old[s], new[s], item[s])
        else:
            outer[q] = bounds[q] = envelope(DISCOUNT[lo1]-DISCOUNT[hi0], DISCOUNT[hi1]-DISCOUNT[lo0])
        fields[q] = [np.count_nonzero(r0 != r1), int(o0[0] != o1[0]), affected, len(b0), len(b1), int(affected > 16)]
    return bounds, outer, fields


def complete_paths():
    old_receipt = json.loads(OLD_RECEIPT.read_text())
    newer = json.loads(NEW_RECEIPT.read_text())
    assert old_receipt["status"] == "Success" and float(old_receipt["public_ndcg"]) == .3715796696
    old_file = ROOT / old_receipt["local_artifact"]
    actual = {"confirmed_public": digest(old_file), "two_period_file": digest(OUT), "sample_template": digest(TEMPLATE)}
    assert (actual["confirmed_public"], actual["two_period_file"], actual["sample_template"]) == (
        old_receipt["local_sha256"], newer["sha256"], newer["keys_verified"],
    )
    sample = pl.read_parquet(TEMPLATE).sort(KEYS)
    a, b = [pl.read_parquet(p).sort(KEYS) for p in (old_file, OUT)]
    assert a.schema == b.schema == sample.schema
    assert len(a) == len(b) == len(sample) == 2_904_806
    assert not sample.select(KEYS).is_duplicated().any()
    assert all(x.select(KEYS).equals(sample.select(KEYS)) and x["score"].is_finite().all() for x in (a, b))
    meta = pl.read_parquet(str(TEST / "*.parquet"), columns=["feed_id", "timestamp"]).sort("feed_id")
    feed = sample["feed_id"].to_numpy()
    starts, sizes = components(feed)
    np.testing.assert_array_equal(meta["feed_id"].to_numpy(), feed[starts])
    assert len(starts) == 28595 and sizes.max() <= len(DISCOUNT)
    times = meta["timestamp"].to_numpy()
    day, frequency = np.unique(times, return_counts=True)
    lengths = frequency.cumsum()
    distance = np.abs(lengths - len(times) * .30)
    k = distance.argmin()
    assert (distance == distance[k]).sum() == 1 and (day[k], lengths[k]) == (PUBLIC_LAST, 8580)
    public = np.repeat(times <= PUBLIC_LAST, sizes)
    assert np.count_nonzero(times <= PUBLIC_LAST) == 8580 and times[times > PUBLIC_LAST].min() > PUBLIC_LAST
    docs = {**actual, "confirmed_receipt": digest(OLD_RECEIPT), "two_period_receipt": digest(NEW_RECEIPT)}
    definition = {"last_included_timestamp": PUBLIC_LAST, "first_excluded_timestamp": int(times[times > PUBLIC_LAST].min()),
                  "raw_test_feeds": len(times), "ties_cross_boundary": False}
    return a.filter(public), b.filter(public), float(old_receipt["public_ndcg"]), docs, definition


def aggregate(bounds, outer, fields, size, mask):
    values = fields[mask]
    return {"feeds": int(mask.sum()), "candidate_rows": int(size[mask].sum()),
            "feeds_with_changed_order": int((values[:, 0]>0).sum()), "rows_with_changed_rank": int(values[:, 0].sum()),
            "feeds_with_changed_top1": int(values[:, 1].sum()),
            "feeds_with_disputed_ties": int((values[:, 2]>0).sum()), "rows_with_disputed_ties": int(values[:, 2].sum()),
            "tie_blocks_old": int(values[:, 3].sum()), "tie_blocks_new": int(values[:, 4].sum()),
            "feeds_using_only_outer_bound": int(values[:, 5].sum()),
            "ndcg_delta_envelope": bounds[mask].mean(0).tolist(),
            "rank_interval_outer_envelope": outer[mask].mean(0).tolist()}


def conditional_outer(old, new, items, starts, sizes, printed, unconstrained):
    """Dual bounds constrained by the published mean of the old ranking."""
    precision = 1e-10  # Allows either display rounding or truncation at 10 places.
    n = int(sizes.max())
    base = np.zeros((len(starts), n), dtype=np.float64)
    inc = np.full_like(base, -np.inf)
    dec = inc.copy()
    for q, (a, size) in enumerate(zip(starts, sizes)):
        s = slice(a, a+size)
        _, r0, old_blocks = ranks(old[s], items[s])
        _, r1, blocks = ranks(new[s], items[s])
        if old_blocks:
            raise ValueError("This conditional bound expects an untied published predecessor")
        earliest, latest, _ = tie_bounds(r1, blocks)
        base[q, :size] = DISCOUNT[r0]
        inc[q, :size] = DISCOUNT[earliest] - base[q, :size]
        dec[q, :size] = base[q, :size] - DISCOUNT[latest]
    inverse = 1 / IDCG[1:n+1]
    answers = []
    for sign, delta, old_bound in [(1, inc, unconstrained[1]), (-1, dec, -unconstrained[0])]:
        def dual(lam):
            weights = np.sort(delta - lam * base, axis=1)[:, ::-1]
            extrema = (weights.cumsum(axis=1)*inverse).max(axis=1)
            return float(np.maximum(extrema, -lam).mean() + lam*printed + abs(lam)*precision)

        np.testing.assert_allclose(dual(0), old_bound, atol=2e-14, rtol=0.)
        opt = minimize_scalar(dual, method="bounded", bounds=(-2., 2.), options={"xatol": 2e-6})
        if not opt.success:
            raise RuntimeError("Failed to minimize the certified dual function")
        # Each candidate gives a valid outer bound. No assumption about
        # the exact dual optimum or the existence of a tightening is needed.
        value, lam = min((float(opt.fun), float(opt.x)), (dual(0.), 0.))
        answers.append((sign*value, lam))
    return {"ndcg_delta_outer_envelope": [answers[1][0], answers[0][0]],
            "lambda_for_lower_upper": [answers[1][1], answers[0][1]], "reported_baseline_rounding_radius": precision}


def val_orientation():
    raw, _, _, base, _ = baselines()
    f, i, y, t, uid = (raw[k].to_numpy() for k in ("feed_id", "item_id", "target", "timestamp", "user_id"))
    keys, old, recent = arrays("val")
    assert keys.cast(raw.select(KEYS).schema).equals(raw.select(KEYS))
    receipt = json.loads(NEW_RECEIPT.read_text())
    new = apply(base["choice_release"], old, recent, f, receipt["calibration"])
    judge = official_scorer()
    bins = json.loads(BINS.read_text())["bins"]
    report = {}
    conditions = (("early", (t > FIT_END) & (t <= TUNE_END)), ("late", t > TUNE_END))
    for name, selected in conditions:
        ff, ii, yy = f[selected], i[selected], y[selected]
        st, n = components(ff)
        u = uid[selected][st]
        u = np.where(u > 0, u, -1-ff[st].astype(np.int64))
        a, b = base["public_predecessor"][selected].astype(np.float32), new[selected].astype(np.float32)
        bounds, outer, fields = compare(a, b, ii, st, n)
        aa, top_a = ranked_metrics(a, ff, ii, yy)
        bb, top_b = ranked_metrics(b, ff, ii, yy)
        for score, observed in [(a, aa), (b, bb)]:
            official = judge(pl.DataFrame({"feed_id": ff, "target": yy, "score": score}))
            np.testing.assert_allclose(official["ndcg"], observed.mean(), atol=1e-12, rtol=0)
        official = receipt["waves"][name]["public_predecessor"]["all"]
        np.testing.assert_allclose([aa.mean(), bb.mean(), (bb-aa).mean()],
                                   [official[k] for k in ("baseline", "ndcg", "delta")], atol=1e-12, rtol=0)
        d = bb-aa
        d[np.abs(d)<1e-14] = 0.
        np.testing.assert_array_less(bounds[:, 0]-1e-12, d)
        np.testing.assert_array_less(d, bounds[:, 1]+1e-12)
        reach = aggregate(bounds, outer, fields, n, np.ones(len(st), dtype=bool))
        lo, hi = reach["ndcg_delta_envelope"]
        pa, pb = yy[top_a] > 0, yy[top_b] > 0
        report[name] = {**reach, "incumbent_ndcg": float(aa.mean()), "two_period_ndcg": float(bb.mean()),
                        "observed": paired_bootstrap(d, u, count=3000),
                        "public_length_reweighted_observed_delta": transfer(d, n, bins),
                        "gross_ndcg_gain": float(np.maximum(d, 0.).mean()),
                        "gross_ndcg_loss": float(-np.minimum(d, 0.).mean()),
                        "realized_net_divided_by_upside": float(d.mean()/hi),
                        "realized_gross_gain_divided_by_upside": float(np.maximum(d, 0.).mean()/hi),
                        "realized_gross_loss_divided_by_downside": float(np.minimum(d, 0.).mean()/lo),
                        "observed_fraction_along_lower_upper": float((d.mean()-lo)/(hi-lo)),
                        "first_fixed": int((pb & ~pa).sum()), "first_lost": int((~pb & pa).sum())}
    return report


def main():
    a, b, old_score, hashes, definition = complete_paths()
    f, item, old = (a[k].to_numpy() for k in ["feed_id", "item_id", "score"])
    new = b["score"].to_numpy()
    starts, n = components(f)
    bounds, outer, fields = compare(old, new, item, starts, n)
    public = aggregate(bounds, outer, fields, n, np.ones(len(starts), dtype=bool))
    public["by_size"] = {k: aggregate(bounds, outer, fields, n, m) for k, m in (
        ("short", n <= 50), ("middle", (n>=51)&(n<=119)), ("long", n >= 120),
    )}
    rng = np.random.default_rng(SEED)
    sample = np.flatnonzero((n<=14)&(fields[:, 0]>0))
    size = min(16, len(sample))
    for q in rng.choice(sample, size=size, replace=False):
        start = starts[q]
        s = slice(start, start+n[q])
        np.testing.assert_allclose(bounds[q], exhaustive_check(old[s], new[s]), atol=2e-15, rtol=0)
    stronger = conditional_outer(old, new, item, starts, n, old_score, public["rank_interval_outer_envelope"])
    lo, hi = public["ndcg_delta_envelope"]
    low_tight, high_tight = stronger["ndcg_delta_outer_envelope"]
    rounding = stronger["reported_baseline_rounding_radius"]
    gap = GOAL-old_score
    public.update({"conditioned_on_published_incumbent": stronger,
                   "hypothetical_new_score_envelope": [old_score+lo, old_score+hi],
                   "hypothetical_new_score_outer_envelope_conditioned": [
                       old_score+low_tight-rounding, old_score+high_tight+rounding,
                   ],
                   "required_net_delta": gap, "required_delta_divided_by_unconditional_upside": gap/hi,
                   "required_delta_divided_by_conditioned_upside": gap/high_tight,
                   "required_fraction_along_lower_upper": (gap-lo)/(hi-lo)})
    result = {"confirmed_score": old_score, "goal": GOAL, "input_sha256": hashes, "public_definition": definition,
              "public": public, "validation": val_orientation(),
              "independent_exhaustive_small_public_feeds_checked": size, "seed": SEED}
    (HERE / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

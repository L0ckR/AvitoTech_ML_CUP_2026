"""Validate full two-period ranking and measure the reach of exposure substitutes."""
import json

import numpy as np
import polars as pl

from .data import HERE, KEYS, WORK
from ..choice_expert.evaluate import BINS, FIT_END, TUNE_END, components, official_scorer, ranked_metrics, transfer
from ..cross_category_audience.evaluate import combine
from ..exact_covisits.recent.data import HERE as RECENT
from ..exact_covisits.recent.evaluate import arrays
from ..exact_covisits.recent.release import apply, depths
from ..organic_choices.evaluate import baselines
from experiments.neural_fulltrain_20261117.compare import ordinal, paired_bootstrap


def same_prevalence(flag, paired, table, feed, microtime, anchor, items):
    _, sizes = components(feed)
    length = np.repeat(sizes, sizes)
    depth = length + 1 - ordinal(feed, items, anchor)
    category = table["category_id"].fill_null(-1).to_numpy()
    degree = table["degree"].to_numpy()
    strata = np.column_stack((
        np.digitize(microtime, [FIT_END+1, TUNE_END+1]), category,
        np.digitize(depth, [6, 11, 21, 31, 51, 81, 121]),
        np.floor(np.log2(np.maximum(degree, 1))).astype(int),
        np.digitize(length, [51, 120]),
    ))
    eligible = np.flatnonzero(paired)
    _, groups = np.unique(strata[eligible], axis=0, return_inverse=True)
    rng = np.random.default_rng(944531)
    order = np.lexsort((rng.random(len(eligible)), groups))
    rows = eligible[order]
    group = groups[order]
    boundaries = np.r_[0, np.flatnonzero(np.diff(group))+1, len(rows)]
    donor = np.roll(rows, -1)
    donor[boundaries[1:]-1] = rows[boundaries[:-1]]
    out = flag.copy()
    out[rows] = flag[donor]
    np.testing.assert_array_equal(strata[rows], strata[donor])
    assert out.sum() == flag.sum() and not (out[~paired] > 0).any()
    return out


def addon(anchor, features, y, fit, feed):
    # Convert the fitted relative coefficient to the frozen score units.
    # Group centering adds a slate-wide constant. Keep unchanged rows
    # exactly equal to the archived score instead of introducing rounding ties.
    _, weights = combine(anchor.astype(np.float64), features, y, fit, feed)
    x = np.column_stack(features)
    coef = np.asarray(weights["coef"])
    delta = x @ (coef[1:] / np.asarray(weights["scale"]) / coef[0])
    return (anchor + delta).astype(np.float32), weights


def coverage(mask, feed, items, y, first, depth, ref):
    start, size = components(feed)
    rank = (np.repeat(size, size) + 1 - depth).astype(np.float32)
    np.testing.assert_allclose(ranked_metrics(rank, feed, items, y)[0], ref, atol=1e-12, rtol=0)
    top = mask & (y > 0)
    deep = first > 30
    capacity = np.max(size) + 1
    score_plus = rank.copy()
    score_plus[top] += capacity
    score_free = score_plus.copy()
    score_free[mask & ~top] -= capacity
    promote = ranked_metrics(score_plus, feed, items, y)[0] - ref
    rearrange = ranked_metrics(score_free, feed, items, y)[0] - ref
    return {
        "rows": int(mask.sum()),
        "feeds": int(np.maximum.reduceat(mask, start).sum()),
        "positive_rows": int(top.sum()),
        "positive_rows_at_31_plus": int((top & (depth > 30)).sum()),
        "covered_31_plus_feeds": int((deep & np.maximum.reduceat(top, start)).sum()),
        "oracle_only_promote_true_positive": float(promote.mean()),
        "oracle_all_supported_positions": float(rearrange.mean()),
        "oracle_deep_positive_mean_over_all_feeds": float(np.where(deep, promote, 0).mean()),
    }


def main():
    raw, fit, _, prev, _ = baselines()
    q = pl.read_parquet(WORK / "coverage.parquet")
    keys, old, recent = arrays("val")
    assert keys.equals(q.select(KEYS))
    assert q.select(KEYS).cast(raw.select(KEYS).schema).equals(raw.select(KEYS))
    q = q.join(pl.read_parquet(WORK / "query_items.parquet"), on="item_id",
               validate="m:1", how="left", maintain_order="left")
    assert keys.equals(q.select(KEYS))
    f, i, y, t, uid = (raw[k].to_numpy() for k in ("feed_id", "item_id", "target", "timestamp", "user_id"))
    receipt = json.loads((RECENT / "results.json").read_text())
    original = apply(prev["choice_release"], old, recent, f, receipt["weights"]["two_weights"])
    paired = q["paired"].to_numpy() > 0
    novel = ~(old | recent)
    co = [
        paired.astype(np.float32),
        np.where(paired, np.log1p(q["degree"].to_numpy()), 0).astype(np.float32),
        np.where(paired, q["head"].to_numpy() / np.maximum(1, q["degree"].to_numpy()), 0).astype(np.float32),
        np.where(paired, q["reached"].to_numpy() / np.maximum(1, q["degree"].to_numpy()), 0).astype(np.float32),
        np.where(paired, q["max_j"].to_numpy(), 0).astype(np.float32),
    ]
    real, sham, full = (q[k].to_numpy() for k in ("paired_real", "paired_shuffled", "any_real"))
    assert not ((paired | (full > 0)) & ~novel).any()
    equal_prevalence = same_prevalence(real, paired, q, f, t, original, i)
    models = {"two_periods": original}
    coefficients = {}
    for name, inputs in (
        ("exposure_only", co), ("matched_alias", [*co, real]), ("matched_shuffled", [*co, sham]),
        ("matched_equal_prevalence", [*co, equal_prevalence]),
        ("all_real_aliases", [full]),
    ):
        models[name], coefficients[name] = addon(original, inputs, y, fit, f)
        applied = paired if name != "all_real_aliases" else full > 0
        np.testing.assert_array_equal(models[name][~applied], original[~applied])
    # Apply precisely the recent witness coefficient in the score space of
    # the final ensemble, without any extra training or return-dependent gate.
    v = receipt["weights"]["two_weights"]["coef"][2] / receipt["weights"]["two_weights"]["scale"][1]
    models["fixed_bonus_real"] = (original + v * real).astype(np.float32)
    models["fixed_bonus_shuffled"] = (original + v * sham).astype(np.float32)
    models["fixed_bonus_equal_prevalence"] = (original + v * equal_prevalence).astype(np.float32)
    bins = json.loads(BINS.read_text())["bins"]
    judge = official_scorer()
    compare = [
        ("exposure_only", "two_periods"), ("matched_alias", "two_periods"), ("matched_alias", "exposure_only"),
        ("matched_alias", "matched_shuffled"), ("all_real_aliases", "two_periods"),
        ("matched_alias", "matched_equal_prevalence"),
        ("fixed_bonus_real", "two_periods"), ("fixed_bonus_real", "fixed_bonus_shuffled"),
        ("fixed_bonus_real", "fixed_bonus_equal_prevalence"),
    ]
    facts = {
        "exposure_source": json.loads((WORK / "source.json").read_text()),
        "transfer": json.loads((WORK / "transfer.json").read_text()),
        "fit_feeds": int(np.unique(f[fit]).size),
        "fit_rows_with_matched_alias": int((fit & paired).sum()),
        "fit_rows_with_any_witness": int((fit & (full > 0)).sum()),
        "equal_prevalence_changed_flags": int((real != equal_prevalence).sum()),
        "coef": coefficients, "fixed_recent_bonus": v, "waves": {},
    }
    for name, mask in (("early", (t > FIT_END) & (t <= TUNE_END)), ("late", t > TUNE_END)):
        ff, ii, yy = f[mask], i[mask], y[mask]
        starts, sizes = components(ff)
        users = uid[mask][starts]
        valid_users = np.where(users > 0, users, -ff[starts].astype(np.int64)-1)
        assert len(starts) == {"early": 2069, "late": 4811}[name]
        ranks = depths(original[mask], ff, ii, yy)
        first = np.minimum.reduceat(np.where(yy > 0, ranks, 1000), starts)
        ndcg, top = {}, {}
        for param, score in models.items():
            z = score[mask]
            ndcg[param], top[param] = ranked_metrics(z, ff, ii, yy)
            off = judge(pl.DataFrame({"feed_id": ff, "target": yy, "score": z}))
            np.testing.assert_allclose(ndcg[param].mean(), off["ndcg"], atol=1e-12, rtol=0)
        ref = ndcg["two_periods"]
        prior = receipt["waves"][name]["versus_base"]["two_weights"]["ndcg"]
        np.testing.assert_allclose(ref.mean(), prior, atol=1e-12, rtol=0)
        counts = {}
        for key, candidate in {
            "currently_has_exact": ~novel,
            "shown": novel & (q["degree"].to_numpy() > 0),
            "at_least_two_previous_viewers": novel & (q["degree"].to_numpy() >= 2),
            "qualified_audience_any": novel & (q["aliases"].to_numpy() > 0),
            "qualified_audience_jaccard075": novel & (q["above75"].to_numpy() > 0),
            "qualified_identical_audience": novel & (q["identical"].to_numpy() > 0),
            "qualified_cross_slate": novel & (q["across"].to_numpy() > 0),
            **{k: q[k].to_numpy() > 0 for k in (
                "eligible", "paired", "any_real", "paired_real", "paired_shuffled", "across_real",
            )},
        }.items():
            counts[key] = coverage(candidate[mask], ff, ii, yy, first, ranks, ref)
        comparisons = {}
        for test, old_model in compare:
            delta = ndcg[test] - ndcg[old_model]
            yes, prior = yy[top[test]] > 0, yy[top[old_model]] > 0
            comparisons[f"{test}_vs_{old_model}"] = {
                **paired_bootstrap(delta, valid_users, count=3000),
                "public_length_weighted_delta": transfer(delta, sizes, bins),
                "first_fixed": int((yes & ~prior).sum()),
                "first_lost": int((~yes & prior).sum()),
                "deep_first_fixed": int((yes & ~prior & (first > 30)).sum()),
            }
        facts["waves"][name] = {"feeds": len(starts), "candidates": int(mask.sum()), "positives": int(yy.sum()),
                                 "first_positive_at_31_plus_feeds": int((first > 30).sum()),
                                 "equal_prevalence_changed_flags": int(((real != equal_prevalence) & mask).sum()),
                                 "coverage": counts, "ndcg": {k: float(n.mean()) for k, n in ndcg.items()},
                                 "comparisons": comparisons}
        print(name, facts["waves"][name]["ndcg"], counts["qualified_audience_any"], counts["any_real"], flush=True)
    (HERE / "results.json").write_text(json.dumps(facts, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

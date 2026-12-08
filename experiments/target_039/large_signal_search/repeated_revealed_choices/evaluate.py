"""Official full-list evaluation, with identical support and chronological OOF calibration."""

import json
import numpy as np
import polars as pl
from .data import HERE, WORK, OLD
from ..organic_choices.evaluate import baselines
from ..exact_covisits.recent.evaluate import arrays
from ..exact_covisits.recent.release import apply, HERE as COV, depths
from ..choice_expert.evaluate import (
    components,
    ranked_metrics,
    official_scorer,
    FIT_END,
    TUNE_END,
    BINS,
    transfer,
)
from ..cross_category_audience.evaluate import combine


def main():
    keys, old, recent = arrays("val")
    raw, fit, _, prior, _ = baselines()
    assert keys.cast(raw.select("feed_id", "item_id").schema).equals(
        raw.select("feed_id", "item_id")
    )
    f, t, i, y = [
        raw[k].to_numpy() for k in ("feed_id", "timestamp", "item_id", "target")
    ]
    b = apply(
        prior["choice_release"],
        old,
        recent,
        f,
        json.loads((COV / "submission.json").read_text())["calibration"],
    )
    incoming = pl.read_parquet(WORK / "official-scores.parquet")
    key = ["feed_id", "item_id", "target"]
    expected = raw.select(key)
    assert expected.join(
        incoming.select(key).cast(expected.schema), on=key, validate="1:1", how="inner"
    ).height == len(incoming)
    frame = expected.join(
        incoming, on=key, how="left", validate="1:1", maintain_order="left"
    )
    scores = {
        c: frame[c].fill_null(False if c in ["common", "own_support"] else 0).to_numpy()
        for c in incoming.columns
        if c not in key
    }
    names = {
        "support": ["common"],
        "positive": ["common", "only_positive"],
        "own": ["common", "only_positive", "own_increment"],
        "donor": ["common", "only_positive", "donor_increment"],
        "raw_positive": ["common", "only_positive_raw"],
        "raw_own": ["common", "only_positive_raw", "own_raw"],
        "raw_donor": ["common", "only_positive_raw", "donor_raw"],
        "own_whole_head": ["common", "own"],
        "donor_whole_head": ["common", "donor"],
        "all_own": ["own_support", "own_fullcoverage"],
        "all_raw": ["own_support", "own_raw_fullcoverage"],
    }
    st, n = components(f)
    metrics = {"baseline": b}
    cw = {}
    nd = {}
    for arm, cols in names.items():
        s, w = combine(b.astype("f8"), [scores[k] for k in cols], y, fit, f)
        has = np.repeat(np.maximum.reduceat(scores[cols[0]], st), n)
        # With no observable source pair, preserve the original ordering and scores exactly.
        metrics[arm] = np.where(has, s, b)
        cw[arm] = w
    prior_ids = pl.read_parquet(OLD / "val-pairs.parquet")["feed_id"].to_numpy()
    public = json.loads(BINS.read_text())["bins"]
    judge = official_scorer()
    for wave, sel in [
        ("early", (t > FIT_END) & (t <= TUNE_END)),
        ("late", t > TUNE_END),
    ]:
        ff, ii, yy, bb = [a[sel] for a in (f, i, y, b)]
        start, length = components(ff)
        old_rank = depths(bb, ff, ii, yy)
        val = {}
        support = {}
        sources = {}
        for typ in ["own_support", "common"]:
            hit = scores[typ][sel]
            seen = np.maximum.reduceat(hit, start)
            # The best feasible reordering with arbitrary scores for covered rows and fixed uncovered order.
            ideal = np.where(hit, np.where(yy > 0, 1e5, -1e5), bb)
            oracle = ranked_metrics(ideal, ff, ii, yy)[0]
            base = ranked_metrics(bb, ff, ii, yy)[0]
            support[typ] = dict(
                feeds=int(seen.sum()),
                candidates=int(hit.sum()),
                positives=int((yy * hit).sum()),
                positive_feeds=int(np.maximum.reduceat((yy > 0) & hit, start).sum()),
                deep_pos=int(((old_rank > 30) & (yy > 0) & hit).sum()),
                total_positives=int(yy.sum()),
                available_oracle=float((oracle - base).mean()),
            )
        for arm, v in metrics.items():
            s = v[sel]
            vv, top = ranked_metrics(s, ff, ii, yy)
            val[arm] = (vv, top)
            check = judge(pl.DataFrame(dict(feed_id=ff, target=yy, score=s)))["ndcg"]
            np.testing.assert_allclose(vv.mean(), check, atol=1e-12, rtol=0)
        for arm, (v, top) in val.items():
            baseline, oldtop = val["baseline"]
            di = v - baseline
            ar = metrics[arm][sel]
            rank = depths(ar, ff, ii, yy)
            sources[arm] = dict(
                ndcg=float(v.mean()),
                delta=float(di.mean()),
                to_positive=float((v - val["positive"][0]).mean()),
                to_donor=float((v - val["donor"][0]).mean()),
                to_raw_positive=float((v - val["raw_positive"][0]).mean()),
                to_raw_donor=float((v - val["raw_donor"][0]).mean()),
                first_fixed=int(((yy[top] > 0) & (yy[oldtop] == 0)).sum()),
                first_lost=int(((yy[top] == 0) & (yy[oldtop] > 0)).sum()),
                deep_to_top10=int(((old_rank > 30) & (rank <= 10) & (yy > 0)).sum()),
                top10_to_deep=int(((old_rank <= 10) & (rank > 30) & (yy > 0)).sum()),
                public_length_weighted=transfer(di, length, public),
            )
        z = np.isin(ff[start], prior_ids)
        nd[wave] = dict(
            feeds=len(start),
            feeds_with_prior=int(z.sum()),
            coverage=support,
            variants=sources,
        )
    output = dict(
        calibration_feeds=int(len(np.unique(f[fit]))),
        calibration_common_candidates=int(scores["common"][fit].sum()),
        weights=cw,
        waves=nd,
    )
    (HERE / "official-results.json").write_text(json.dumps(output, indent=2) + "\n")
    print(
        nd["early"]["coverage"],
        nd["late"]["coverage"],
        {w: v["variants"]["own"] for w, v in nd.items()},
        flush=True,
    )


if __name__ == "__main__":
    main()

"""Separate the contribution to group propensity from reordering inside each true co-visit group."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from ..choice_expert.evaluate import (
    FIT_END,
    TUNE_END,
    components,
    ranked_metrics,
    official_scorer,
)
from ..exact_covisits.recent.evaluate import arrays
from ..exact_covisits.recent.release import HERE as COV, apply
from ..organic_choices.evaluate import baselines
from .oracle import evaluate, permuted_groups

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-graph-readout-r02")


def parts(base, increment, group, feed, groups):
    # Use sums of exp after subtraction of the groupwise peak for numerical stability.
    code = feed * groups + group
    m = np.full(groups * (feed.max() + 1), -np.inf)
    np.maximum.at(m, code, base)
    w = np.exp(base - m[code])
    denom = np.bincount(code, weights=w, minlength=len(m)).clip(1e-50)
    numer = np.bincount(code, weights=w * np.exp(increment), minlength=len(m)).clip(
        1e-50
    )
    group_delta = np.log(numer[code] / denom[code])
    return group_delta, increment - group_delta


def main():
    raw, _, _, models, _ = baselines()
    keys, old, new = arrays("val")
    assert keys.cast(raw.select("feed_id", "item_id").schema).equals(
        raw.select("feed_id", "item_id")
    )
    ff, ii, tt, yy = [
        raw[k].to_numpy() for k in ("feed_id", "item_id", "timestamp", "target")
    ]
    base = apply(
        models["choice_release"],
        old,
        new,
        ff,
        json.loads((COV / "submission.json").read_text())["calibration"],
    )
    groups = old.astype("i8") + 2 * new
    weights = json.loads((HERE / "results.json").read_text())["splits"]["inner"]["arms"]
    deltas = {
        k: np.load(WORK / f"{k}-delta.npy") * v["selected"] for k, v in weights.items()
    }
    judge = official_scorer()
    out = {}
    oracles = {}
    st, n = components(ff)
    shuffled = permuted_groups(groups, base, ff, ii, st, n)
    for wave, take in [
        ("early", (tt > FIT_END) & (tt <= TUNE_END)),
        ("late", tt > TUNE_END),
    ]:
        f, it, y, b, g = ff[take], ii[take], yy[take], base[take], groups[take]
        s, n = components(f)
        q = np.repeat(np.arange(len(s)), n)
        ref, ref_lead = ranked_metrics(b, f, it, y)
        oracles[wave] = {
            name: evaluate(f, it, y, b, value)
            for name, value in [("real", g), ("shuffled", shuffled[take])]
        }
        order = np.lexsort((it, y, -b, f))
        depth = np.empty(len(b), dtype="i4")
        depth[order] = np.arange(len(b)) - np.repeat(s, n) + 1

        def metrics(delta):
            new = (b + delta).astype("f4")
            nd, top = ranked_metrics(new, f, it, y)
            np.testing.assert_allclose(
                judge(pl.DataFrame(dict(feed_id=f, target=y, score=new)))["ndcg"],
                nd.mean(),
                atol=1e-12,
                rtol=0,
            )
            z = np.lexsort((it, y, -new, f))
            alt = np.empty(len(b), "i4")
            alt[z] = np.arange(len(b)) - np.repeat(s, n) + 1
            return dict(
                delta=float((nd - ref).mean()),
                ndcg=float(nd.mean()),
                label_gains_at_1=int(((y[top] > 0) & (y[ref_lead] == 0)).sum()),
                label_losses_at_1=int(((y[top] == 0) & (y[ref_lead] > 0)).sum()),
                positives_from_below30_to_top10=int(
                    ((y > 0) & (depth > 30) & (alt <= 10)).sum()
                ),
                positives_from_top10_to_below30=int(
                    ((y > 0) & (depth <= 10) & (alt > 30)).sum()
                ),
            )

        rs = {}
        for arm, all_delta in deltas.items():
            d = all_delta[take]
            cross, within = parts(b.astype("f8"), d.astype("f8"), g, q, 4)
            np.testing.assert_allclose(cross + within, d, rtol=0, atol=1e-9)
            rs[arm] = {
                "full": metrics(d),
                "true_group_mass_only": metrics(cross),
                "within_true_group_only": metrics(within),
            }
        out[wave] = rs
    (HERE / "oracle.json").write_text(json.dumps(oracles, indent=2) + "\n")
    (HERE / "decomposition.json").write_text(json.dumps(out, indent=2) + "\n")
    print(oracles)
    print({w: s["real"] for w, s in out.items()})


if __name__ == "__main__":
    main()

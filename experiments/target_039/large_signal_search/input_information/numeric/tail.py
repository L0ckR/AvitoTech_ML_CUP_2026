"""Recover the original item-engagement magnitude when the deployed tensor saturates."""

from pathlib import Path
import numpy as np
import polars as pl

from .census import WORK, save
from ...catalog_comparisons.missing_history_context.direct.evaluate import fit_readout
from ...sequential_transducer.context_readout.fit import make_baseline
from ...target_guided_updates.evaluate import FIT_END, TUNE_END, assess, compare, official_scorer
from ...production_budget_audit.stage import inventory
from experiments.target_039.position_permutation.refit import train as native

GRID = [0, 0.25, 0.5, 1.0]


def source():
    paths, _, eight, _, _ = inventory()
    # Compute the position denominator and sufficient statistics on all original, allowed train rows.
    excluded = np.load("/tmp/avito-missing-history-context/exclude.npy")
    raw = (
        pl.scan_parquet([paths[j] for j in eight])
        .select("user_id", "timestamp", "item_id", "category_id", "pos", "target")
        .filter(
            (pl.col("user_id") > 0)
            & ~pl.col("user_id").is_in(pl.Series(excluded).implode())
            & (pl.col("timestamp") < 1790024448)
        )
        .explode("item_id", "category_id", "pos", "target")
        .collect()
    )
    rates = raw.group_by("pos").agg(((pl.col("target").sum() + 0.4) / (pl.len() + 20)).alias("expected"))
    item = (
        raw.join(rates, on="pos", validate="m:1")
        .group_by("item_id")
        .agg(
            pl.len().alias("shown"),
            pl.col("category_id").first(),
            pl.col("category_id").n_unique().alias("codes"),
            ((1 + pl.col("target").sum()) / (1 + pl.col("expected").sum())).cast(pl.Float32).alias("engage"),
        )
        .sort("item_id")
    )
    return item


def main():
    p = np.load(WORK / "numeric.npz")
    d, bb, old, meta = make_baseline()
    f, i, y, t, cal = (d[k] for k in ["f", "i", "y", "t", "prior"])
    assert np.array_equal(p["feed"], f) and np.array_equal(p["item"], i)
    item = source()
    ids = item["item_id"].to_numpy()
    views = item["shown"].to_numpy()
    cat = item["category_id"].to_numpy()
    engagement = item["engage"].to_numpy()
    norm = native.load_state(666)["normalization"]
    idx = norm["features"].index("item_engagement")
    m, s = np.float32(norm["mean"][idx]), np.float32(norm["scale"][idx])
    z = (engagement - m) / s
    observed = p["engagement"]
    shown = np.expm1(p["views"]).round().astype("i4")
    ix = np.searchsorted(ids, i).clip(max=len(ids) - 1)
    exact = ids[ix] == i
    prev = Path("/tmp/avito-production-budget-audit/val")
    keys = np.load(prev / "terms.npy")
    check = np.load(prev / "real8.npy", mmap_mode="r")[np.searchsorted(keys, i)]
    np.testing.assert_allclose(engagement[ix[exact]], check[exact, 1], atol=3e-6, rtol=0)
    covered = (
        exact
        & (observed > 10)
        & (z[ix] > 10)
        & (shown == views[ix])
        & (cat[ix] == p["cat"])
        & (item["codes"].to_numpy()[ix] == 1)
    )
    near = covered & (abs(engagement[ix] - (observed * s + m)) <= 1e-4)
    exact_rule = near.sum() >= 0.5 * covered.sum()
    if exact_rule:
        covered = near
    # Degree and category are pre-impression source properties. No validation field enters donor assignment.
    rng = np.random.default_rng(994107)
    tail = np.flatnonzero((z > 10) & (item["codes"].to_numpy() == 1))
    strata = cat[tail].astype("i8") * 64 + np.minimum(views[tail], 32)
    order = np.argsort(strata, kind="stable")
    groups = np.split(tail[order], np.flatnonzero(np.diff(strata[order])) + 1)
    assigned = np.arange(len(ids))
    shufflable = np.zeros(len(ids), bool)
    for q in groups:
        if len(q) > 1:
            perm = rng.permutation(q)
            assigned[perm] = np.roll(perm, len(perm) // 2)
            shufflable[q] = True
    covered &= shufflable[ix]
    v = np.where(covered, np.log1p(np.maximum(z[ix] - 10, 0)), 0).astype("f4")
    sham = np.where(covered, np.log1p(np.maximum(z[assigned[ix]] - 10, 0)), 0).astype("f4")
    assert np.all(cat[ix[covered]] == cat[assigned[ix[covered]]])
    base = bb.astype("f8")
    sco = {}
    param = {}
    dose = {}
    curves = {}

    def train(k, features, ref):
        pred, param[k] = fit_readout(features, ref, y, f, old)
        curves[k] = [
            float(assess((ref[cal] + a * pred[cal]).astype("f4"), f[cal], i[cal], y[cal])["ndcg"].mean())
            for a in GRID
        ]
        dose[k] = GRID[int(np.argmax(curves[k]))]
        return pred

    generic = np.column_stack([covered.astype("f4"), covered * p["views"]])
    gp = train("common", generic, base)
    common = base + dose["common"] * gp
    real = train("real", v[:, None], common)
    ss = train("sham", sham[:, None], common)
    same = sham * param["real"]["weights"][0]
    sco.update(
        base=base,
        common=common,
        real=common + dose["real"] * real,
        sham=common + dose["sham"] * ss,
        sham_same_weights=common + dose["real"] * same,
        real_unit=common + real,
        sham_same_unit=common + same,
    )
    report = {}
    judge = official_scorer()
    for wave, mask in [
        ("fit", old),
        ("prior", cal),
        ("early", (t > FIT_END) & (t <= TUNE_END)),
        ("late", t > TUNE_END),
    ]:
        eligible = covered & mask
        ff = f[mask]
        ii = i[mask]
        yy = y[mask]
        o = {
            k: assess(x[mask].astype("f4"), ff, ii, yy, judge if k in ("base", "real") else None)
            for k, x in sco.items()
        }
        comp = (
            [(k, "base") for k in sco if k != "base"]
            + [("real", k) for k in ["common", "sham", "sham_same_weights"]]
            + [("real_unit", "sham_same_unit")]
        )
        cand = np.flatnonzero(eligible)
        up = []
        down = []
        # Compare each positive with its nearest baseline negative within the SAME feed and saturation regime.
        for q in np.split(cand, np.flatnonzero(np.diff(f[cand])) + 1):
            pos = q[y[q] > 0]
            neg = q[y[q] == 0]
            if len(pos) and len(neg):
                for a in pos:
                    up.append(a)
                    down.append(neg[np.argmin(abs(base[a] - base[neg]))])
        a, b = np.asarray(up, "i4"), np.asarray(down, "i4")
        margins = {
            k: x[a].astype("f8") - x[b]
            for k, x in [
                ("tail", v),
                ("sham", sham),
                ("real_logits", sco["real"]),
                ("sham_same_weights", sco["sham_same_weights"]),
            ]
        }
        report[wave] = dict(
            covered_rows=int(eligible.sum()),
            covered_positives=int(y[eligible].sum()),
            covered_feeds=len(np.unique(f[eligible])),
            compare={k + "_vs_" + j: compare(o[k], o[j], yy) for k, j in comp},
            same_feed_nearest_other_tail_pairs=len(a),
            true_positive_wins_ties_losses={
                k: [int((m > 0).sum()), int((m == 0).sum()), int((m < 0).sum())] for k, m in margins.items()
            },
        )
    save(
        "tail",
        dict(
            source_unique=len(ids),
            total_allowed_above_threshold=len(tail),
            strict_close_enough=int(near.sum()),
            agreement_at_1e_4_required=bool(exact_rule),
            source_anchor_items_with_same_category_and_exposure_pool=int(shufflable.sum()),
            dose=dose,
            calibration=curves,
            weights=param,
            waves=report,
        ),
    )
    print(
        "TAIL",
        dose,
        {k: (x["covered_positives"], x["compare"]["real_vs_base"]["delta"]) for k, x in report.items()},
        flush=True,
    )


if __name__ == "__main__":
    main()

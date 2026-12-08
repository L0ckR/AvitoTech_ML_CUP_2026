"""Contrast explicit historical rejections with the same eligible, outcome-shuffled comparisons."""

import json
import numpy as np
import polars as pl
from scipy.optimize import minimize_scalar
from .stage import HERE, WORK, SHARED, FILES
from ..all_shards_boost.evaluate import raw_inputs
from ..choice_expert.evaluate import (
    components,
    official_scorer,
    FIT_END,
    TUNE_END,
    ranked_metrics,
    centered,
)
from ..exact_covisits.recent.release import depths
from ..full_list_sampling.evaluate import pairwise


def signals(x):
    count, win, loss, sham, expected, weight, real, fake, neg = x.T
    assert np.array_equal(count, win + loss) and np.all((count == 0) == (weight == 0))
    real = real / (0.25 + weight)
    fake = fake / (0.25 + weight)
    return {
        "penalty": np.minimum(0.0, real),
        "sham_penalty": np.minimum(0.0, fake),
        "signed": real,
        "sham_signed": fake,
        "opportunity": np.log1p(count),
    }


def train(b, x, f, y, fit):
    a, n = components(f)
    s = centered(x.astype(float), a, n)
    scale = max(s[fit].std(), 1e-6)
    s /= scale
    bb = b[fit].astype(float)
    xx = s[fit]
    yy = y[fit].astype(float)
    a, n = components(f[fit])
    yy /= np.repeat(np.add.reduceat(yy, a).clip(1), n)

    def objective(beta):
        v = bb + beta * xx
        v -= np.repeat(np.maximum.reduceat(v, a), n)
        return (
            -yy @ (v - np.repeat(np.log(np.add.reduceat(np.exp(v), a)), n)) / len(a)
            + 0.005 * beta**2
        )

    res = minimize_scalar(
        objective, method="bounded", bounds=(0, 2), options={"xatol": 1e-9}
    )
    coeff = res.x if objective(res.x) < objective(0) else 0.0
    return (b.astype(float) + coeff * s).astype("f4"), dict(
        coefficient=coeff, scale=float(scale)
    )


def gather_pairs(f, i, c, y, loc, pos, require_witness=None):
    a, n = components(f)
    left = []
    right = []
    group = []
    for nr, (s, g) in enumerate(zip(a, n)):
        rows = np.arange(s, s + g)
        yy = rows[y[rows] > 0]
        nn = rows[y[rows] == 0]
        options = []
        for l in yy:
            ok = nn[(c[nn] == c[l]) & (i[nn] != i[l]) & (i[nn] > 0)]
            if require_witness is not None and not require_witness[l]:
                ok = ok[require_witness[ok]]
            if len(ok) and pos:
                ok = ok[(loc[l] - loc[ok] >= 1) & (loc[l] - loc[ok] <= 5)]
            if not len(ok):
                continue
            j = ok[np.lexsort((i[ok], np.abs(loc[ok] - loc[l])))[0]]
            options.append((abs(loc[j] - loc[l]), i[l], i[j], l, j))
        if options:
            _, _, _, l, r = min(options)
            left.append(l)
            right.append(r)
            group.append(nr)
    return np.asarray(left), np.asarray(right)


def comparisons(f, i, c, y, loc, pos, obs, src):
    l, r = gather_pairs(f, i, c, y, loc, pos)
    out = {}
    count = obs[:, 0]
    wins = obs[:, 1]
    loss = obs[:, 2]
    e = src["penalty"]
    for name, yes in [
        ("all", np.ones(len(l), bool)),
        ("either_observed", (count[l] + count[r]) > 0),
        ("different_true_penalties", e[l] != e[r]),
        ("both_observed", (count[l] > 0) & (count[r] > 0)),
        ("any_past_loss", (loss[l] + loss[r]) > 0),
    ]:
        ll, rr = l[yes], r[yes]
        out[name] = {"pairs": len(ll), "scores": {}}
        for k, sc in src.items():
            v = sc[ll] - sc[rr]
            out[name]["scores"][k] = dict(
                win=int((v > 0).sum()),
                loss=int((v < 0).sum()),
                tie=int((v == 0).sum()),
                accuracy_with_half_ties=float(np.mean((v > 0) + 0.5 * (v == 0)))
                if len(ll)
                else None,
            )
    ll, rr = gather_pairs(f, i, c, y, loc, pos, require_witness=count > 0)
    out["closest_with_explicit_history"] = {"pairs": len(ll), "scores": {}}
    for k, v in src.items():
        z = v[ll] - v[rr]
        out["closest_with_explicit_history"]["scores"][k] = dict(
            win=int((z > 0).sum()),
            loss=int((z < 0).sum()),
            tie=int((z == 0).sum()),
            accuracy_with_half_ties=float(np.mean((z > 0) + 0.5 * (z == 0)))
            if len(ll)
            else None,
        )
    return out


def main():
    frame = pl.read_parquet(SHARED / "query.parquet")
    packed = np.memmap(WORK / "evidence.bin", dtype="f4", mode="r").reshape(-1, 3, 9)
    assert len(packed) == len(frame)
    is_val = (frame["wave"] == "v").to_numpy()
    val = frame.filter(pl.Series(is_val))
    hd = frame.filter(pl.Series(~is_val))
    raw, fit, base, _ = raw_inputs()
    assert (
        val.select("feed_id", "item_id", "target")
        .cast(raw.select("feed_id", "item_id", "target").schema)
        .equals(raw.select("feed_id", "item_id", "target"))
    )
    hids = hd["feed_id"].unique()
    hp = (
        pl.scan_parquet(FILES)
        .filter(pl.col("feed_id").is_in(hids.implode()))
        .select("feed_id", "item_id", "pos")
        .explode("item_id", "pos")
        .group_by("feed_id", "item_id")
        .agg(pl.col("pos").min())
        .collect()
    )
    hh = (
        hd.with_row_index("rn")
        .join(hp, on=["feed_id", "item_id"], how="left", validate="m:1")
        .sort("rn")
    )
    hsrc = signals(packed[~is_val, 1, :])
    assert hh["pos"].null_count() == 0
    hkeys = [
        hh[k].to_numpy() for k in ["feed_id", "item_id", "category_id", "target", "pos"]
    ]
    source = comparisons(*hkeys, True, packed[~is_val, 1, :], hsrc)
    f, i, y, t = [
        raw[k].to_numpy() for k in ["feed_id", "item_id", "target", "timestamp"]
    ]
    cat = val["category_id"].to_numpy()
    v = packed[is_val]
    s = signals(v[:, 1, :])
    pred = {}
    weights = {}
    for k, x in s.items():
        pred[k], weights[k] = train(base, x, f, y, fit)
    ref = official_scorer()
    result = {}
    for name, m in [("early", (t > FIT_END) & (t <= TUNE_END)), ("late", t > TUNE_END)]:
        ff, ii, yy, b = f[m], i[m], y[m], base[m]
        st, n = components(ff)
        rank = depths(b, ff, ii, yy)
        d = {
            "feeds": len(n),
            "positives": int(yy.sum()),
            "coverage": {},
            "scores": {},
            "paired": {},
        }
        for tag, xx in zip(
            ["any_rival", "same_rival_type", "exact_rival_id"],
            [v[m, k] for k in range(3)],
        ):
            ok = xx[:, 0] > 0
            neg = xx[:, 2] > 0
            d["coverage"][tag] = dict(
                candidates=int(ok.sum()),
                feeds=int(np.maximum.reduceat(ok, st).sum()),
                positive=int((ok & (yy > 0)).sum()),
                actual_skipped_rows=int(neg.sum()),
                positives_previously_skipped=int((neg & (yy > 0)).sum()),
                true_negative_skips_in_current_top10=int(
                    (neg & (yy == 0) & (rank <= 10)).sum()
                ),
                actual_and_sham_change_rows=int(
                    (np.abs(xx[:, 6] - xx[:, 7]) > 1e-8).sum()
                ),
            )
        d["paired"] = comparisons(
            ff,
            ii,
            cat[m],
            yy,
            b,
            False,
            v[m, 1],
            {**{k: z[m] for k, z in s.items()}, "incumbent": b},
        )
        for k, sc in {"base": base, **pred}.items():
            score = sc[m]
            nd = ref(pl.DataFrame(dict(feed_id=ff, target=yy, score=score)))["ndcg"]
            d["scores"][k] = {"ndcg": nd, **pairwise(score, b, ff, ii, yy)}
        d["penalty_vs_sham"] = pairwise(
            pred["penalty"][m], pred["sham_penalty"][m], ff, ii, yy
        )
        oracle = b.copy()
        oracle[(v[m, 1, 2] > 0) & (yy == 0)] = b.min() - 10
        d["oracle_selective_demotion_only_among_previously_skipped"] = float(
            (
                ranked_metrics(oracle, ff, ii, yy)[0] - ranked_metrics(b, ff, ii, yy)[0]
            ).mean()
        )
        result[name] = d
        print(
            name,
            d["coverage"]["same_rival_type"],
            {k: round(z["full_ndcg_delta"], 7) for k, z in d["scores"].items()},
            flush=True,
        )
    (HERE / "results.json").write_text(
        json.dumps(
            dict(
                training_feeds=int(np.unique(f[fit]).size),
                weights=weights,
                source_validation=source,
                waves=result,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()

"""Compare the NDCG contribution of residual score dependence and marginal evidence."""

import json
from pathlib import Path

import numpy as np
from .model import FAMILIES, fit_stratum
from ..cross_source_stack.proper import gather, residuals, transform
from ..input_information.sequence_negatives.choice_pilot.data import ARCHIVE
from ..target_guided_updates.evaluate import assess, compare, official_scorer

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-expert-dependence")
GRID = (0.0, 1 / 32, 1 / 16, 1 / 8, 1 / 4)


def save(name, data):
    (HERE / (name + ".json")).write_text(
        json.dumps(data, indent=2, allow_nan=False, default=lambda x: x.item()) + "\n"
    )


def stratify(f, i, b, off):
    size = np.diff(off)
    rank = np.empty(len(f), "i4")
    order = np.lexsort((i, -b, f))
    rank[order] = np.arange(len(i)) - np.repeat(off[:-1], size) + 1
    length = np.repeat(np.searchsorted([50, 119], size), size)
    band = np.searchsorted([3, 10, 30], rank)
    fine = np.searchsorted([1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 80, 120, 180], rank)
    return length * 4 + band, fine


def prepare(split):
    d = dict(np.load(ARCHIVE)) if split == "val" else None
    keys, signals, _, _ = gather(split)
    f = keys["feed_id"].to_numpy()
    i = keys["item_id"].to_numpy()
    if split == "val":
        b, off = d["b"], d["off"]
        np.testing.assert_array_equal(f, d["f"])
        np.testing.assert_array_equal(i, d["i"])
        train = np.repeat(d["fit"], np.diff(off))
        scale = None
    else:
        import polars as pl
        from ..supervised_item_identity.crossed_context.evaluate import INCUMBENT

        public = pl.read_parquet(INCUMBENT).sort("feed_id", "item_id")
        assert keys.equals(public.select("feed_id", "item_id").cast(keys.schema))
        b = public["score"].to_numpy()
        off = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1, len(f)]
        train = None
        scale = json.loads((HERE / "parameters.json").read_text())["raw_scale"]
    z, scale = transform(
        {k: signals[k] for k in FAMILIES}, f, b, old=train, scale=scale
    )
    x = residuals(z, f, b)
    band, fine = stratify(f, i, b, off)
    assert x.shape == (len(b), len(FAMILIES)) and np.isfinite(x).all()
    return d, b, off, x, band, fine, scale


def fit_all(d, x, strata, fine, cat):
    n = np.diff(d["off"])
    t = np.repeat(d["fit"], n)
    fit_y = d["y"].astype(bool)
    k = np.add.reduceat(fit_y.astype("i4"), d["off"][:-1])
    assert k.min() > 0
    disc = np.cumsum(1 / np.log2(np.arange(k.max()) + 2))
    weights = np.repeat(1 / disc[k - 1], n)
    models = {}
    for cell in np.unique(strata):
        m = t & (strata == cell)
        models[int(cell)] = fit_stratum(
            x[m],
            fit_y[m],
            weights[m],
            cat[m],
            fine[m],
            np.random.default_rng(22206 + int(cell)),
        )
    return models


def apply_all(x, cells, models):
    out = {}
    for cell, model in models.items():
        m = cells == cell
        for k, arr in model.score(x[m]).items():
            if k not in out:
                out[k] = np.zeros(len(x), "f8")
            out[k][m] = arr
    assert all(np.isfinite(v).all() for v in out.values())
    return out


def center(z, off):
    size = np.diff(off)
    return z - np.repeat(np.add.reduceat(z, off[:-1]) / size, size)


def main():
    WORK.mkdir(exist_ok=True)
    d, b, off, x, strata, fine, raw_scale = prepare("val")
    f, i, y = (d[k] for k in "fiy")
    n = np.diff(off)
    cat = np.load("/tmp/avito-supervised-item-identity/trajectory-choice/val/cat.npy")
    item = np.load("/tmp/avito-supervised-item-identity/trajectory-choice/val/item.npy")
    np.testing.assert_array_equal(item, i)
    models = fit_all(d, x, strata, fine, cat)
    raw = apply_all(x, strata, models)

    def rms(z):
        return np.sqrt((np.add.reduceat(z * z, off[:-1]) / n)[d["fit"]].mean())

    base_rms = rms(center(b.astype("f8"), off))
    z = {k: center(v, off) for k, v in raw.items()}
    factor = {k: base_rms / rms(v) for k, v in z.items()}
    for k in ("label_control", "independent_positive"):
        factor[k] = factor["dependence"]
    masks = {k: np.repeat(d[k], n) for k in ("fit", "cal", "early", "late")}
    ref = {
        k: assess(b[m], f[m], i[m], y[m], official_scorer()) for k, m in masks.items()
    }

    def metrics(t, k, w, official=False):
        m = masks[t]
        v = (b[m].astype("f8") + w * factor[k] * z[k][m]).astype("f4")
        return assess(v, f[m], i[m], y[m], official_scorer() if official else None)

    curves = {
        k: [
            float((metrics("cal", k, w)["ndcg"] - ref["cal"]["ndcg"]).mean())
            for w in GRID
        ]
        for k in raw
    }
    chosen = {k: GRID[int(np.argmax(v))] for k, v in curves.items()}
    waves = {}
    for t in ("early", "late"):
        waves[t] = {"base": float(ref[t]["ndcg"].mean())}
        for label, weights in (
            ("selected", chosen),
            ("matched", {k: chosen["dependence"] for k in raw}),
            ("fixed", {k: 1 / 8 for k in raw}),
        ):
            p = {k: metrics(t, k, w, True) for k, w in weights.items()}
            yy = y[masks[t]]
            view = {k: compare(s, ref[t], yy) for k, s in p.items()}
            view["true_vs_label_control"] = compare(
                p["dependence"], p["label_control"], yy
            )
            view["joint_vs_shared"] = compare(p["joint"], p["shared"], yy)
            waves[t][label] = view
    release = chosen["dependence"] > 0 and all(
        w["matched"][k]["delta"] > 0
        for w in waves.values()
        for k in ("dependence", "true_vs_label_control")
    )
    save(
        "parameters",
        dict(
            raw_scale=raw_scale,
            scales=factor,
            stratum={
                c: dict(
                    positives=m.positive_rows,
                    pair=m.strongest,
                    positive_correlation=m.corr1.tolist(),
                    negative_correlation=m.corr0.tolist(),
                )
                for c, m in models.items()
            },
        ),
    )
    save(
        "results",
        dict(
            channels=FAMILIES,
            grid=GRID,
            cal=curves,
            chosen=chosen,
            waves=waves,
            eligible_for_test=bool(release),
        ),
    )
    np.savez(WORK / "scores.npz", **raw)
    print(
        chosen,
        {k: q["matched"]["dependence"]["delta"] for k, q in waves.items()},
        release,
        flush=True,
    )


if __name__ == "__main__":
    main()

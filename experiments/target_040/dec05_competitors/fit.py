"""Estimate local substitute effects with a same-category shuffled-neighbour control."""

import json
from types import SimpleNamespace
import numpy as np
import polars as pl
from .. import validation
from ..dec04_ensemble.mixer import C, HOST, layout
from ..dec04_readout.ridge import bootstrap, fisher, fit, score, zscore
from ..dec04_signal.competition import load
from ..dec04_signal.fit import center
from ..fdx_pilot import blend, verify
from .graph import OUT

SOURCE = {
    "full": (C / "fdx-pilot-all", "fdx"),
    "ep2": (C / "dec04_neural/e125-checkpoints", "source"),
    "native": (HOST / "dec04_native/exam-adapted", "early"),
    "native_fixed": (HOST / "dec04_native/exam-adapted", "swa"),
}
POLICIES = ("control", "placebo", "neighbours")
ALPHAS = (0.0, 0.20, 0.50, 1.0)


def signals(mode, split):
    folder, tag = SOURCE[mode]
    primary = np.load(folder / f"{tag}-{split}.npy")
    if mode == "full":
        one = np.load(folder / f"baseline-{split}.npy")
        two = np.load(folder / f"teacher-{split}.npy")
    else:
        f, tag = SOURCE["native" if mode == "ep2" else "ep2"]
        if mode == "native_fixed":
            f, tag = C / "dec04_neural/e125", "source"
        one = np.load(f / f"{tag}-{split}.npy")
        two = np.load(C / f"dec04_neural/content/source-{split}.npy")
    return primary, one, two


def local_fields(adj, sim, gap_cat, scores, attrs, cats, market, co, n):
    width = 23
    raw = np.empty((len(adj), width), dtype="f4")
    # Slates are kept intact in each block. Local graph indices are relative to the parent slate.
    for i in range(0, len(n), 384):
        size = n[i : i + 384]
        r = np.arange(co[i], co[i] + size.sum())
        ix = adj[r].astype("i4") + np.repeat(co[i : i + 384], size)[:, None]
        s = sim[r].astype("f4")
        valid = s > -0.99
        peak = np.max(np.where(valid, s, -1), axis=1)
        w = np.exp(12 * (s - peak[:, None])) * valid
        w /= w.sum(axis=1, keepdims=True).clip(min=1e-8)
        f = scores[r, 0]
        parent = scores[ix]
        d = parent - scores[r, None, :]
        d = np.clip(d, -6, 6)
        mean = (w[:, :, None] * d).sum(axis=1)
        same = cats[ix] == cats[r, None]
        same_market = (market[ix] == market[r, None]) & (market[r, None] > 0)
        higher = np.clip(d[:, :, 0], 0, 6)
        lower = np.clip(-d[:, :, 0], 0, 6)
        density = (valid * np.exp(10 * (s - 0.75))).sum(axis=1).clip(0, 100)
        support = np.maximum((valid * same).sum(axis=1), 0)
        local = np.column_stack(
            (
                peak,
                np.log1p(density),
                np.log1p(support),
                (w * same_market).sum(1),
                mean[:, 0],
                mean[:, 1] - mean[:, 0],
                mean[:, 2] - mean[:, 0],
                (w * higher).sum(1),
                (w * lower).sum(1),
                (w * higher * higher).sum(1),
                (w * np.tanh(d[:, :, 0]) * same_market).sum(1),
                (
                    w
                    * (d[:, :, 0] * d[:, :, 1] < 0)
                    * np.clip(np.abs(d[:, :, 1] - d[:, :, 0]), 0, 4)
                ).sum(1),
                (w[:, :, None] * (attrs[r, None, :] - attrs[ix])).sum(axis=1),
                (w * higher).sum(1) * np.tanh(f),
                (w * lower).sum(1) * np.tanh(f),
                mean[:, 0] * peak,
                (w * higher * same).sum(1),
                np.tanh(gap_cat[r]) * mean[:, 0],
                (w * higher).sum(1) * np.log1p(density),
                np.where(valid[:, 0], d[:, 0, 0], 0),
            )
        )
        if local.shape[1] != width:
            raise ValueError(f"Unexpected feature width {local.shape}")
        raw[r] = local.clip(-12, 12)
    return raw


def design(mode, split, placebo=True):
    tab, co, n, g = layout(split)
    raw, one, two = signals(mode, split)
    a = raw - np.repeat(np.maximum.reduceat(raw, co), n)
    heads = np.column_stack([zscore(v, n).clip(-5, 5) for v in (raw, one, two)])
    attrs = np.column_stack(
        [
            zscore(np.nan_to_num(load(split, f"cand_f{k}"), nan=0.0), n).clip(-5, 5)
            for k in (1, 3, 4, 5)
        ]
    )
    cats = load(split, "cand_category_id")
    market = np.load(
        HOST / f"dec04_catalog/{split}-candidate-regions.npy", mmap_mode="r"
    )
    cells = g.astype("i8") * 54 + cats
    pop = np.bincount(cells, minlength=len(n) * 54).clip(1)
    mu = (np.bincount(cells, weights=heads[:, 0], minlength=len(pop)) / pop)[cells]
    gap = heads[:, 0] - mu
    cofit = tuple(
        [
            heads[:, 0],
            heads[:, 1] - heads[:, 0],
            heads[:, 2] - heads[:, 0],
            np.tanh(heads[:, 0]) * (heads[:, 1] - heads[:, 0]),
            gap,
            np.log(pop[cells]),
            attrs,
        ]
    )
    q = np.load(
        HOST / f"dec04_bounded_covis/readout/{split}-features.npy", mmap_mode="r"
    )
    stream = np.load(HOST / f"dec04_streams/{split}-source-controls.npy", mmap_mode="r")
    c = center(np.column_stack([*cofit, q, stream[:, 0]]), n)
    graph = np.load(OUT / f"{split}-graph.npy", mmap_mode="r")
    indices = {}
    parts = [c]
    indices["control"] = np.arange(c.shape[1])
    for name, key in [("neighbours", "local"), ("placebo", "placebo")]:
        if not placebo and name == "placebo":
            continue
        xx = center(
            local_fields(
                graph[key], graph["sim"], gap, heads, attrs, cats, market, co, n
            ),
            n,
        )
        j = sum(x.shape[1] for x in parts)
        indices[name] = np.r_[indices["control"], np.arange(j, j + xx.shape[1])]
        parts.append(xx)
    x = np.column_stack(parts).astype("f4")
    if not np.isfinite(x).all() or not np.isfinite(a).all():
        raise ValueError("Nonfinite candidate graph")
    return tab, n, a.astype("f4"), x, indices


def tune(stats, cols, x, a, y, n):
    best = (-np.inf, 0.0, 0.0)
    h, g, f = stats
    sub = (h[np.ix_(cols, cols)], g[cols], f)
    for ridge in (0.20, 0.8):
        ww = fit(sub, len(cols), ridge)
        d = x[:, cols] @ ww
        for alpha in ALPHAS:
            metric = float(score(n, y, a + alpha * d).mean())
            if metric > best[0]:
                best = (metric, alpha, ridge)
    return best


def main(mode, forward_only=False):
    f, n, a, x, cols = design(mode, "val")
    print(mode, "design", x.shape, flush=True)
    folder = OUT / mode
    folder.mkdir(exist_ok=True, parents=True)
    y = load("val", "cand_target")
    g = np.repeat(np.arange(len(n)), n)
    ts = f["timestamp"].to_numpy()
    user = f["user_id"].to_numpy()
    fi = f["feed_id"].to_numpy()
    keys = np.column_stack([fi[g], load("val", "cand_item_id")])
    lab = verify.validation_frame(
        SimpleNamespace(raw=blend.TEMPLATE.parent, flat=blend.FLAT), f, g, keys
    )
    np.testing.assert_array_equal(y, lab["target"].to_numpy())
    tt, _, _, tg = layout("test")
    tu = tt["user_id"].to_numpy()

    def known(u):
        return u[u > 0]

    past = ts <= validation.FIT_END
    early = ~past & (ts <= validation.TUNE_END)
    late = ts > validation.TUNE_END
    fit_time = past & ~np.isin(user, np.r_[known(tu), known(user[~past])])
    allow = ~np.isin(user, known(tu))
    assert fit_time.sum() == 7492 and early.sum() == 2069 and late.sum() == 4811
    group = np.where(user > 0, user, -1 - fi.astype("i8"))
    un, iu = np.unique(group, return_inverse=True)
    fold = (np.random.default_rng(20261205).permutation(len(un)) % 5)[iu]
    clean_early = early & allow & ~np.isin(user, known(user[late]))
    assert clean_early.sum() == 2052
    sums = {}
    sets = (
        [("past", fit_time)]
        if forward_only
        else [("without_test", allow), ("past", fit_time)]
    )
    for key, mask in sets:
        parts = [fisher(x, a, y, n, mask & (fold == k)) for k in range(5)]
        sums[key] = [tuple(sum(p[i] for p in parts) for i in range(3)), parts]
    params = {key: [] for key in POLICIES}
    configs = {key: [] for key in POLICIES}
    preds = {key: {"temporal": a.copy(), "oof": np.empty_like(a)} for key in POLICIES}
    if forward_only:
        before = json.loads((folder / "metrics.json").read_text())
        for name in POLICIES:
            preds[name]["oof"] = np.load(folder / f"{name}-oof-val.npy")
    for k in [-1] if forward_only else range(-1, 5):
        tune_mask = clean_early.copy() if k < 0 else early.copy()
        train = sums["past"][0]
        final = train
        held = ~past
        if k >= 0:
            tune_mask &= allow & (fold != k)
            held = fold == k
            assert not np.intersect1d(group[held], group[allow & (fold != k)]).size
            train = [v - q for v, q in zip(sums["past"][0], sums["past"][1][k])]
            final = [
                v - q
                for v, q in zip(sums["without_test"][0], sums["without_test"][1][k])
            ]
        rr = tune_mask[g]
        xx = x[rr]
        aa = a[rr]
        yy = y[rr]
        ns = n[tune_mask]
        rh = held[g]
        for name, c in cols.items():
            val, alpha, ridge = tune(train, c, xx, aa, yy, ns)
            h, gr, nf = final
            w = alpha * fit((h[np.ix_(c, c)], gr[c], nf), len(c), ridge)
            pred = a[rh] + x[rh][:, c] @ w
            preds[name]["temporal" if k < 0 else "oof"][rh] = pred
            if k >= 0:
                params[name].append(w)
            configs[name].append(dict(k=k, alpha=alpha, ridge=ridge, early=val))
    del x
    official, sig = validation.organizer_scorer(C / "baseline.zip")
    report = dict(
        source=mode,
        scorer=sig,
        historical_fit=int(fit_time.sum()),
        labels_from_new_train=0,
        splits=dict(all=len(n), early=int(early.sum()), late=int(late.sum())),
        forward_tune_feeds=int(clean_early.sum()),
        configs=configs,
        arms={},
    )
    for name in POLICIES:
        arm = {}
        for tag, part, mask in [
            ("early", "temporal", early),
            ("late", "temporal", late),
            ("all", "oof", np.full(len(n), True)),
        ]:
            p = preds[name][part]
            val = score(n, y, p)[mask]
            baseline = score(n, y, a)[mask]
            ctrl = score(n, y, preds["control"][part])[mask]
            null = score(n, y, preds["placebo"][part])[mask]
            data = (
                lab.select("feed_id", "target")
                .with_columns(pl.Series("score", p))
                .filter(mask[g])
            )
            v = float(official(data)["ndcg"])
            np.testing.assert_allclose(v, val.mean(), rtol=0, atol=1e-10)
            arm[tag] = dict(
                ndcg=v,
                raw=float(baseline.mean()),
                delta_vs_control=float((val - ctrl).mean()),
                ci_control=bootstrap(val - ctrl, user[mask], fi[mask], 41092),
                delta_vs_placebo=float((val - null).mean()),
                ci_placebo=bootstrap(val - null, user[mask], fi[mask], 11239),
            )
        for part, p in preds[name].items():
            np.save(folder / f"{name}-{part}-val.npy", p)
        report["arms"][name] = arm
        print(
            mode,
            name,
            [
                (k, round(v["ndcg"], 9), round(v["delta_vs_control"], 9))
                for k, v in arm.items()
            ],
            flush=True,
        )
    if forward_only:
        for name in POLICIES:
            report["configs"][name].extend(before["configs"][name][1:])
            if "test" in before["arms"][name]:
                report["arms"][name]["test"] = before["arms"][name]["test"]
        (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    (folder / "val.json").write_text(json.dumps(report, indent=2) + "\n")
    if forward_only:
        return
    _, _, at, xt, tc = design(mode, "test", placebo=False)
    tk = np.column_stack([tt["feed_id"].to_numpy()[tg], load("test", "cand_item_id")])
    for name in ("control", "neighbours"):
        c = tc[name]
        pt = at + xt[:, c] @ np.mean(params[name], axis=0)
        np.save(folder / f"{name}-test.npy", pt)
        report["arms"][name]["test"] = blend.serialize_submission(
            folder / f"{name}-submission.parquet", pt, tk, blend.TEMPLATE
        )
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(mode, "done", flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forward-only", action="store_true")
    parser.add_argument("modes", nargs="*")
    args = parser.parse_args()
    for name in args.modes or ["full", "ep2", "native", "native_fixed"]:
        main(name, forward_only=args.forward_only)

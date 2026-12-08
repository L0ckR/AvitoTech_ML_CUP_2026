"""Estimate the NDCG benefit of promoting one substitute for the current top item."""

import json
from types import SimpleNamespace
import numpy as np
import polars as pl
from .. import validation
from ..dec04_ensemble.mixer import C, HOST, layout
from ..dec04_readout.ridge import bootstrap, score, zscore
from ..dec04_signal.competition import load
from ..fdx_pilot import blend, verify
from .fit import signals
from .graph import OUT
from .transfer import BASES

LIMITS = (np.inf, 0.0, 0.01, 0.025, 0.05)


def load_context(mode, split):
    f, off, n, g = layout(split)
    raw, one, two = signals(mode, split)
    layers = [raw, one, two]
    layers.extend(load(split, f"cand_f{k}") for k in (1, 3, 4, 5))
    covis = np.load(
        HOST / f"dec04_bounded_covis/readout/{split}-features.npy", mmap_mode="r"
    )
    vote = np.load(C / f"dec04_signal/{split}-features.npy", mmap_mode="r")
    click = np.load(HOST / f"dec04_streams/{split}-source-controls.npy", mmap_mode="r")
    layers.extend(covis[:, i] for i in (0, 1, 2, 3, 5, 6, 7))
    layers.extend(vote[:, i] for i in (0, 2, 3, 4, 7, 10, 12))
    layers.append(click[:, 0])
    x = np.column_stack(
        [zscore(np.nan_to_num(v, nan=0), n).clip(-5, 5) for v in layers]
    )
    graph = np.load(OUT / f"{split}-graph.npy", mmap_mode="r")
    cat = load(split, "cand_category_id")
    market = np.load(
        HOST / f"dec04_catalog/{split}-candidate-regions.npy", mmap_mode="r"
    )
    return f, off, n, g, raw, x, graph, cat, market


def pairs(ctx, anchor, depth, key):
    _, off, n, g, raw, all_x, graph, cat, market = ctx
    top = np.empty((len(n), depth), "i4")
    rank = np.empty(len(g), "i2")
    for i, (start, count) in enumerate(zip(off, n)):
        ix = np.argsort(-anchor[start : start + count], kind="stable")
        k = min(count, depth)
        top[i] = start + np.resize(ix[:k], depth)
        rank[start + ix] = np.arange(count)
    # Dataset has at least five items per slate; avoid training off padding otherwise.
    s = np.repeat(top[:, :, None], 6, axis=2)
    d = off[:, None, None] + graph[key][top].astype("i4")
    sim = graph["sim"][top].astype("f4")
    valid = (
        (sim > -0.99)
        & (rank[d] > rank[s])
        & (np.arange(depth)[None, :, None] < n[:, None, None])
    )
    blocked = 1 - np.log(2) / np.log(rank[d] + 2.0)
    blocked = np.maximum(blocked, 0).astype("f4")
    z = zscore(anchor, n).clip(-6, 6)
    diff = (all_x[d] - all_x[s]).clip(-8, 8)
    gap = (z[d] - z[s]).clip(-8, 2)
    logrank = np.log1p(rank[d]).astype("f4")
    same = (cat[d] == cat[s]).astype("f4")
    marketmatch = ((market[d] == market[s]) & (market[s] > 0)).astype("f4")
    features = np.concatenate(
        [
            np.stack(
                [
                    np.ones_like(gap),
                    gap,
                    logrank,
                    np.log1p(rank[s]),
                    sim,
                    same,
                    marketmatch,
                    gap * gap,
                    gap * sim,
                    logrank * sim,
                    gap * same,
                    np.tanh(z[s]),
                    np.tanh(z[d]),
                ],
                axis=-1,
            ),
            diff,
            diff[:, :, :, :7] * sim[:, :, :, None],
            diff[:, :, :, :7] * np.tanh(gap[:, :, :, None]),
            np.abs(diff[:, :, :, :3]),
            diff[:, :, :, :3] * np.tanh(z[s])[:, :, :, None],
        ],
        axis=-1,
    ).astype("f4")
    if not np.all(np.isfinite(features)):
        raise ValueError("Nonfinite swap features")
    return s, d, valid, blocked, features


def apply(a, pairs, v, tau):
    s, d, valid, b, _ = pairs
    utility = np.where(valid, v * b, -np.inf)[:, 0, :]
    j = np.argmax(utility, axis=1)
    ii = np.arange(len(s))
    use = utility[ii, j] > tau
    origin = s[use, 0, 0]
    dest = d[ii[use], 0, j[use]]
    pred = a.copy()
    pred[origin] = a[dest]
    pred[dest] = a[origin]
    return pred, use


def main(mode):
    ctx = load_context(mode, "val")
    f, _, n, g, a, *_ = ctx
    y = load("val", "cand_target")
    u, fi, t = (f[k].to_numpy() for k in ("user_id", "feed_id", "timestamp"))
    base_name, base_dir, files = BASES[mode]
    bases = {
        k: np.load(base_dir / f"{file}.npy")
        for k, file in zip(("oof", "temporal"), files[:2])
    }
    pars = pairs(ctx, a, 5, "local")
    s, d, valid, b, xx = pars
    mass = np.add.reduceat(y, np.cumsum(n) - n).astype("i4")
    m = int(mass.max())
    idcg = np.r_[0, np.cumsum(1 / np.log2(2 + np.arange(m)))]
    target = (y[d].astype("f4") - y[s]) / np.maximum(idcg[mass, None, None], 1)
    w = valid / np.maximum(valid.sum((1, 2))[:, None, None], 1)
    target = target.astype("f4")

    # Solving on separate buyer partitions lets every held-out buyer be excluded exactly.
    def stats(mask):
        z = xx[mask].reshape(-1, xx.shape[-1])
        ww = w[mask].ravel().astype("f4")
        return (z.T @ (ww[:, None] * z)).astype("f8"), (
            z.T @ (ww * target[mask].ravel())
        ).astype("f8")

    feats = {
        (stage, key): pairs(ctx, base, 1, key)
        for stage, base in bases.items()
        for key in ("local", "placebo")
    }
    test_users = layout("test")[0]["user_id"].to_numpy()
    source = ~np.isin(u, test_users[test_users > 0])
    past = t <= validation.FIT_END
    late = t > validation.TUNE_END
    early = ~(past | late)
    train = source & past & ~np.isin(u, u[(~past) & (u > 0)])
    clean_early = early & source & ~np.isin(u, u[late & (u > 0)])
    assert train.sum() == 7492 and clean_early.sum() == 2052
    group = np.where(u > 0, u, -1 - fi.astype("i8"))
    un, iu = np.unique(group, return_inverse=True)
    fold = (np.random.default_rng(20261205).permutation(len(un)) % 5)[iu]
    ss = {}
    for name, pool in [("past", train), ("all", source)]:
        each = [stats(pool & (fold == k)) for k in range(5)]
        ss[name] = [tuple(sum(p[i] for p in each) for i in (0, 1)), each]

    def coef(name, k):
        h, gr = ss[name][0]
        if k >= 0:
            a, b = ss[name][1][k]
            h = h - a
            gr = gr - b
        return np.linalg.solve(
            h + np.diag(0.35 * np.diag(h).clip(min=1e-4)), gr
        ).astype("f4")

    pred = {
        (stage, key): base.copy()
        for stage, base in bases.items()
        for key in ("local", "placebo")
    }
    change = {key: np.zeros(len(n), "?") for key in pred}
    configs = []
    members = []
    for k in range(-1, 5):
        tune = clean_early if k < 0 else early & source & (fold != k)
        if k >= 0:
            assert not np.intersect1d(group[fold == k], group[tune]).size
        param = coef("past", k)
        tm = feats["temporal", "local"]
        v = tm[-1] @ param
        trials = []
        for tau in LIMITS:
            p, _ = apply(bases["temporal"], tm, v, tau)
            trials.append(float(score(n, y, p)[tune].mean()))
        tau = LIMITS[np.argmax(trials)]
        stage = "temporal" if k < 0 else "oof"
        pfit = param if k < 0 else coef("all", k)
        if k >= 0:
            members.append((pfit, tau))
        ids = ~past if k < 0 else fold == k
        for key in ("local", "placebo"):
            ds = feats[stage, key]
            p, cnt = apply(bases[stage], ds, ds[-1] @ pfit, tau)
            pred[stage, key][ids[g]] = p[ids[g]]
            change[stage, key][ids] = cnt[ids]
        configs.append(
            dict(fold=k, threshold=None if np.isinf(tau) else tau, curve=trials)
        )
    del feats, pars
    path = OUT / mode
    keys = np.column_stack((fi[g], load("val", "cand_item_id")))
    l = verify.validation_frame(
        SimpleNamespace(raw=blend.TEMPLATE.parent, flat=blend.FLAT), f, g, keys
    )
    official, h = validation.organizer_scorer(C / "baseline.zip")
    result = dict(
        base=base_name,
        official_sha256=h,
        fit_queries=int(train.sum()),
        tune_queries=int(clean_early.sum()),
        configs=configs,
        waves={},
    )
    for wave, stage, mask in [
        ("early", "temporal", early),
        ("late", "temporal", late),
        ("all", "oof", np.full(len(n), True)),
    ]:
        vals = {"base": score(n, y, bases[stage])[mask]}
        rec = {}
        for key in ("local", "placebo"):
            p = pred[stage, key]
            values = score(n, y, p)[mask]
            vals[key] = values
            data = (
                l.select("feed_id", "target")
                .with_columns(pl.Series("score", p))
                .filter(mask[g])
            )
            metric = float(official(data)["ndcg"])
            np.testing.assert_allclose(metric, values.mean(), rtol=0, atol=1.0e-10)
            delta = values - vals["base"]
            rec[key] = dict(
                ndcg=metric,
                swaps=int(change[stage, key][mask].sum()),
                delta=float(delta.mean()),
                ci95=bootstrap(delta, u[mask], fi[mask], 84277),
            )
            if key == "local" and wave != "early":
                np.save(path / f"swap-{stage}-val.npy", p)
        delta = vals["local"] - vals["placebo"]
        rec["delta_vs_placebo"] = float(delta.mean())
        rec["ci95_vs_placebo"] = bootstrap(delta, u[mask], fi[mask], 44237)
        result["waves"][wave] = rec
    test_ctx = load_context(mode, "test")
    tt, _, nt, tg, *_ = test_ctx
    base = np.load(base_dir / f"{files[2]}.npy")
    ds = pairs(test_ctx, base, 1, "local")
    members_out = [apply(base, ds, ds[-1] @ wt, tau)[0] for wt, tau in members]
    p = np.mean(members_out, axis=0, dtype="f8").astype("f4")
    np.save(path / "swap-test.npy", p)
    test_keys = np.column_stack(
        (tt["feed_id"].to_numpy()[tg], load("test", "cand_item_id"))
    )
    result["test"] = blend.serialize_submission(
        path / "swap-submission.parquet", p, test_keys, blend.TEMPLATE
    )
    (path / "swap.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        mode,
        [(name, row["local"]) for name, row in result["waves"].items()],
        flush=True,
    )


if __name__ == "__main__":
    for name in ("full", "ep2"):
        main(name)

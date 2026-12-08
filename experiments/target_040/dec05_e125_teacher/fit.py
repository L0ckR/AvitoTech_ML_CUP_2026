"""Distill two external rankings or one local E125 teacher with identical students."""

import argparse
import json
import numpy as np
from ..dec04_ensemble.mixer import HOST, layout, transformed
from ..dec04_stack.distill import donor_scores
from ..dec04_token_distill.distill import rank_stats
from ..dec04_signal.competition import load
from .data import inputs, hidden, bounded_rows, head, DENSITY
from .tokens import OUT

DONOR = HOST / "dec04_token_distill"
STRICT = HOST / "dec05_competitors/ep2"
SEED = 57311
SCALES = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25)
OPTIONS = ("global", "category")


def teachers(f, off, n, g):
    keys = np.column_stack([f["feed_id"].to_numpy()[g], load("test", "cand_item_id")])
    given = donor_scores(dict(keys=keys, tab=f, rowfeed=g))
    cached = np.load(DONOR / "donors.npy", mmap_mode="r")
    np.testing.assert_array_equal(given, cached)
    own = transformed(np.load(DENSITY / "source-test.npy"), off, n, g)[1]
    return np.column_stack([own, given]), keys


def params(x, rows, q, target, cats, g, n, focus=False):
    rng = np.random.default_rng(SEED)
    subset = rng.choice(rows, size=min(64000, len(rows)), replace=False)
    mu = x[subset].mean(0, dtype="f8").astype("f4")
    sd = x[subset].std(0, dtype="f8").clip(0.01).astype("f4")
    proj = (rng.normal(size=(len(mu), 96)) / np.sqrt(len(mu))).astype("f4")
    bias = rng.normal(0, 0.35, size=proj.shape[1]).astype("f4")
    d = len(mu) + proj.shape[1] + 1
    gram = np.zeros((54, d, d), "f8")
    cross = np.zeros((54, d, 3), "f8")
    order = rows[np.argsort(cats[rows], kind="stable")]
    for rr in np.array_split(order, max(1, len(order) // 24000)):
        u = head(x[rr], mu, sd, proj, bias)
        w = (1 / np.minimum(n[g[rr]], 48)).astype("f4")
        if focus:
            w *= 1 + 3 / (1 + np.exp(-3 * (q[rr] - 1)))
        labels = target[rr] - q[rr, None]
        for c in np.unique(cats[rr]):
            ix = cats[rr] == c
            v = u[ix]
            ww = w[ix]
            gram[c] += v.T @ (ww[:, None] * v)
            cross[c] += v.T @ (ww[:, None] * labels[ix])
    h = gram.sum(0)
    hy = cross.sum(0)
    diag = np.diag(h).clip(min=0.001)
    global_w = np.linalg.solve(h + np.diag(0.006 * diag), hy)
    local = []
    for h1, b1 in zip(gram, cross):
        reg = 0.025 * np.diag(h1) + 0.012 * diag
        # The local solution shrinks towards the pooled correction for rare categories.
        local.append(np.linalg.solve(h1 + np.diag(reg), b1 + reg[:, None] * global_w))
    return dict(
        mean=mu,
        sd=sd,
        proj=proj,
        bias=bias,
        global_w=global_w.astype("f4"),
        local_w=np.asarray(local, "f4"),
    )


def predict(x, cat, model, rr=None):
    if rr is None:
        rr = np.arange(len(x))
    output = np.empty((len(rr), 2, 3), "f4")
    for s in range(0, len(rr), 20000):
        ids = rr[s : s + 20000]
        w = output[s : s + len(ids)]
        h = head(x[ids], model["mean"], model["sd"], model["proj"], model["bias"])
        w[:, 0] = h @ model["global_w"]
        for c in np.unique(cat[ids]):
            ix = cat[ids] == c
            w[ix, 1] = h[ix] @ model["local_w"][c]
    return output


def head_agreement(value, teacher, n):
    # Discount teacher gain exponentially in Gaussian-rank space with temperature 0.6.
    # This is a label-free ranking metric used only for the test teacher experiment.
    gains = np.exp(teacher / 0.6)
    group = np.repeat(np.arange(len(n)), n)
    discount = 1 / np.log2(2 + np.arange(int(n.max())))
    discount[10:] = 0
    off = n.cumsum() - n
    slot = np.arange(len(group)) - off[group]

    def dg(p):
        ix = np.lexsort((-p, group))
        return np.add.reduceat(discount[slot] * gains[ix], off)

    return float((dg(value) / dg(teacher)).mean())


def choose(effect, y, n, base, focus=False):
    # Optimize mean per-feed Spearman only on the disjoint development buyer set.
    best = (-np.inf, 0, 0.0)
    trials = []
    for j, key in enumerate(OPTIONS):
        for alpha in SCALES:
            p = base + alpha * effect[:, j]
            rating = (
                head_agreement(p, y, n) if focus else rank_stats(p, y, n)["spearman"]
            )
            trials.append((key, alpha, rating))
            if rating > best[0]:
                best = (rating, j, alpha)
    return dict(
        architecture=OPTIONS[best[1]],
        index=best[1],
        scale=best[2],
        dev_metric=best[0],
        grid=trials,
    )


def consensus(pred, k):
    if k == "external":
        return pred[:, :, 1:].mean(2)
    return pred[:, :, {"self": 0, "E155": 1, "E125b": 2}[k]]


def main(mode):
    folder = OUT / mode
    folder.mkdir(parents=True, exist_ok=True)
    f, off, n, g, q, cat, x = inputs("test")
    target, keys = teachers(f, off, n, g)
    with np.load(DONOR / "test-buyer-partition.npz") as s:
        fit, dev, held = (s[k].copy() for k in ("train", "dev", "held"))
        np.testing.assert_array_equal(s["feed_id"], f["feed_id"].to_numpy())
    user = f["user_id"].to_numpy()
    buyer = np.where(user > 0, user, -1 - f["feed_id"].to_numpy().astype("i8"))
    vu = layout("val")[0]["user_id"].to_numpy()
    assert not np.isin(user[fit | dev], vu[vu > 0]).any()
    assert not np.intersect1d(buyer[fit], buyer[dev | held]).size
    assert not np.intersect1d(buyer[dev], buyer[held]).size
    rows = bounded_rows(q, off, n, fit, focus=mode == "focus")
    tokenpars = {}
    if mode != "raw":
        rng = np.random.default_rng(SEED)
        sample = rng.choice(rows, size=30000, replace=False)
        tok = np.load(OUT / "test-tokens.npy", mmap_mode="r")[sample, 2:].astype("f4")
        mean = tok.mean(0)
        tok -= mean
        vals, vec = np.linalg.eigh(tok.T @ tok / len(tok))
        keep = 48
        proj = vec[:, -keep:].copy()
        scale = np.maximum(np.sqrt(vals[-keep:]), 0.01)
        tokenpars = dict(tok_mean=mean, tok_scale=scale, tok_proj=proj)
        x = np.column_stack([x, hidden("test", mean, scale, proj, off, n)])
    model = params(x, rows, q, target, cat, g, n, focus=mode == "focus")
    np.savez(folder / "model.npz", **model, **tokenpars)
    dr = dev[g]
    hr = held[g]
    dd = predict(x, cat, model, np.flatnonzero(dr))
    strict = transformed(np.load(STRICT / "control-test.npy"), off, n, g)[1]
    strict_on_dev = strict[dr]
    report = dict(
        method=mode,
        external=True,
        donor_train_scope="unknown",
        source_train_feeds=630241,
        teacher_fit_feeds=int(fit.sum()),
        teacher_dev_feeds=int(dev.sum()),
        teacher_held_feeds=int(held.sum()),
        fit_rows=len(rows),
        selection=(
            "discounted teacher gain at 10"
            if mode == "focus"
            else "mean per-feed Spearman"
        )
        + " on disjoint test dev buyers only",
        arms={},
    )
    teachers_by_name = {"self": target[:, 0], "external": target[:, 1:].mean(1)}
    if mode == "focus":
        teachers_by_name.update(E155=target[:, 1], E125b=target[:, 2])
    for k, teacher in teachers_by_name.items():
        d = consensus(dd, k)
        arm = {}
        for name, base in [("e125", q[dr]), ("strict", strict_on_dev)]:
            arm[name] = choose(d, teacher[dr], n[dev], base, focus=mode == "focus")
        report["arms"][k] = arm
    (folder / "selection.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        mode,
        "locked",
        {
            k: {
                nm: (v["architecture"], v["scale"], v["dev_metric"])
                for nm, v in vv.items()
            }
            for k, vv in report["arms"].items()
        },
        flush=True,
    )
    allpred = predict(x, cat, model)
    del x
    for k in teachers_by_name:
        d = consensus(allpred, k)
        for name, base in [("e125", q), ("strict", strict)]:
            cfg = report["arms"][k][name]
            shift = d[:, cfg["index"]] * cfg["scale"]
            p = base + shift
            np.save(folder / f"{k}-{name}-delta-test.npy", shift)
            np.save(folder / f"{k}-{name}-test.npy", p)
            cfg["held_discounted_gain_at_10"] = head_agreement(
                p[hr], teachers_by_name[k][hr], n[held]
            )
            cfg["held"] = {
                nm: rank_stats(p[hr], v[hr], n[held])
                for nm, v in [
                    ("own", target[:, 0]),
                    ("E155", target[:, 1]),
                    ("E125b", target[:, 2]),
                    ("consensus", target[:, 1:].mean(1)),
                ]
            }
    report["base_held"] = {
        name: rank_stats(a[hr], target[hr, 1:].mean(1), n[held])
        for name, a in [("e125", q), ("strict", strict), ("density", target[:, 0])]
    }
    (folder / "held.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        mode,
        "held",
        report["base_held"]["e125"],
        report["arms"]["external"]["e125"]["held"]["consensus"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("raw", "tokens", "focus"))
    main(p.parse_args().mode)

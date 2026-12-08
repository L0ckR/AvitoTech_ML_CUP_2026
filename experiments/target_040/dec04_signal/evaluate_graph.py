"""Measure projected content, then incremental ID factors under the same chronological protocol."""

import argparse
import json

import numpy as np
import polars as pl
from experiments.target_040.validation import FIT_END, TUNE_END
from .competition import FLAT, OUT, load
from .collaborative import DISK
from .graph_features import BASIC, AGG
from .fit import center, fit, metric, report


def run(tag, anchor, affinity=False, exact=False):
    v = pl.read_parquet(FLAT / "val" / "feeds.parquet")
    n = v["M"].to_numpy()
    f = v["feed_id"].to_numpy()
    u = v["user_id"].to_numpy()
    t = v["timestamp"].to_numpy()
    y = load("val", "cand_target")
    first = t <= FIT_END
    e = (t > FIT_END) & (t <= TUNE_END)
    l = t > TUNE_END
    ev = v.filter(pl.Series(e))
    er = np.repeat(e, n)
    waves = {"all": np.ones_like(first), "early": e, "late": l, "fit_oof": first}
    test = pl.read_parquet(FLAT / "test" / "feeds.parquet")
    tu = test["user_id"].to_numpy()
    banned = np.r_[u[~first], tu]
    train = first & ~np.isin(u, banned[banned > 0])
    fold = np.where(u > 0, u, f) % 5
    stage = "exact" if exact else "affinity" if affinity else "graph"
    storage = DISK.parent / "exact-pairs" if exact else DISK
    a = np.load(anchor.format(split="val")) if anchor else np.zeros(n.sum(), "f4")
    ref = metric(v, y, a)
    g = center(np.load(storage / f"val-{stage}.npy"), n)
    z = center(a[:, None], n)
    arms = (
        {"content_readout": [2, 4, 5], "factor_readout": list(range(g.shape[1]))}
        if affinity
        else {
            "content_only": list(range(len(BASIC), len(BASIC) + len(AGG))),
            "hybrid": list(range(g.shape[1])),
        }
    )
    if exact:
        arms = {
            "cluster_pairs": list(range(15, 20)),
            "with_ids": list(range(g.shape[1])),
        }
    reports = {}
    choices = {}
    coef = {}
    scores = {}
    for key, cols in arms.items():
        x = np.column_stack([z, g[:, cols]])
        w = fit(x, a, y, n, train)
        add = (x @ w).astype("f4")
        for k in range(5):
            vrows = np.repeat(first & (fold == k), n)
            add[vrows] = x[vrows] @ fit(x, a, y, n, train & (fold != k))
        screen = {
            alpha: float(metric(ev, y[er], a[er] + alpha * add[er]).mean())
            for alpha in (0.0, 0.25, 0.5, 1.0)
        }
        alpha = max(screen, key=screen.get)
        pred = (a + alpha * add).astype("f4")
        score = metric(v, y, pred)
        choices[key] = screen[alpha]
        coef[key] = (w, alpha)
        scores[key] = pred
        reports[key] = {
            "screen_early": screen,
            "selected": alpha,
            "weights": w.tolist(),
            "validation": report(score, ref, waves),
        }
        print(tag, key, reports[key]["validation"], flush=True)
    best = max(choices, key=choices.get)
    payload = {
        "basis": str(storage / "receipt.json"),
        "rows": len(y),
        "selected_on_early": best,
        "reference": {k: float(ref[m].mean()) for k, m in waves.items()},
        "arms": reports,
    }
    (OUT / (tag + ".json")).write_text(json.dumps(payload, indent=2) + "\n")
    np.save(OUT / (tag + "-val.npy"), scores[best])
    nt = test["M"].to_numpy()
    at = np.load(anchor.format(split="test")) if anchor else np.zeros(nt.sum(), "f4")
    raw = np.load(storage / f"test-{stage}.npy", mmap_mode="r")
    cols = arms[best]
    x = np.column_stack([center(at[:, None], nt), center(raw[:, cols], nt)])
    w, alpha = coef[best]
    pred = (at + alpha * (x @ w)).astype("f4")
    assert np.isfinite(pred).all()
    np.save(OUT / (tag + "-test.npy"), pred)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("anchor", nargs="?")
    p.add_argument("--affinity", action="store_true")
    p.add_argument("--exact", action="store_true")
    opt = p.parse_args()
    run(opt.tag, opt.anchor, opt.affinity, opt.exact)

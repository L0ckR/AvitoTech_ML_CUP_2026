"""Evaluate semantic transition log-lift OOF and on two chronological waves."""

import argparse
import json

import numpy as np
import polars as pl
from experiments.target_040.validation import FIT_END, TUNE_END
from .competition import FLAT, OUT, load
from .fit import center, fit, metric, report


def inputs(split):
    frame = pl.read_parquet(FLAT / split / "feeds.parquet")
    n = frame["M"].to_numpy()
    f = np.load(OUT / (split + "-features.npy"), mmap_mode="r")
    semantic = np.load(OUT / (split + "-semantic.npy"), mmap_mode="r")
    grams = center(semantic, n)
    xraw = [f[:, :4]]
    numerical = np.column_stack([load(split, "cand_f" + str(j)) for j in range(1, 6)])
    xraw += [numerical, (numerical == 0).astype("f4")]
    for knot in (0.15, 0.45, 0.75):
        xraw.append(np.maximum(0, numerical - knot))
    simple = center(np.column_stack(xraw), n)
    return frame, grams, simple


def run(tag, start_files, train_fallback):
    v, g, simple = inputs("val")
    n = v["M"].to_numpy()
    y = load("val", "cand_target")
    u = v["user_id"].to_numpy()
    f = v["feed_id"].to_numpy()
    t = v["timestamp"].to_numpy()
    first = t <= FIT_END
    e = (t > FIT_END) & (t <= TUNE_END)
    l = t > TUNE_END
    waves = {"all": np.ones_like(first), "early": e, "late": l, "fit_oof": first}
    test_users = pl.read_parquet(FLAT / "test" / "feeds.parquet", columns=["user_id"])[
        "user_id"
    ].to_numpy()
    banned = np.r_[u[~first], test_users]
    train = first & ~np.isin(u, banned[banned > 0])
    fold = np.where(u > 0, u, f) % 5
    a = (
        np.load(start_files.format(split="val"))
        if start_files
        else np.zeros(len(y), "f4")
    )
    if start_files is None and not train_fallback:
        raise ValueError("Anchor missing")
    stored = {}
    models = {}
    val_forecasts = {}
    selected_score = {}
    e_rows = np.repeat(e, n)
    ev = v.filter(pl.Series(e))
    for arm in ("control", "semantic"):
        x_control = simple if train_fallback else center(a[:, None], n)
        X = x_control if arm == "control" else np.column_stack([x_control, g])
        w = fit(X, a, y, n, train)
        add = (X @ w).astype("f4")
        for k in range(5):
            mask = np.repeat(first & (fold == k), n)
            add[mask] = X[mask] @ fit(X, a, y, n, train & (fold != k))
        grid = [1.0] if train_fallback else [0.0, 0.25, 0.5, 1.0]
        screen = {
            alpha: float(metric(ev, y[e_rows], a[e_rows] + alpha * add[e_rows]).mean())
            for alpha in grid
        }
        alpha = max(screen, key=screen.get)
        pred = (a + alpha * add).astype("f4")
        val_forecasts[arm] = pred
        models[arm] = (w, alpha)
        selected_score[arm] = screen[alpha]
        score = metric(v, y, pred)
        stored[arm] = {
            "early_screen": screen,
            "selected": alpha,
            "weights": w.tolist(),
            "scores": {key: float(score[mask].mean()) for key, mask in waves.items()},
        }
        print(tag, arm, stored[arm]["scores"], flush=True)
    best = max(selected_score, key=selected_score.get)
    report_card = {
        "tag": tag,
        "anchor": start_files,
        "new_train_roster": "semantic-receipt.json",
        "early_selected_arm": best,
        "arms": stored,
        "comparison": report(
            metric(v, y, val_forecasts["semantic"]),
            metric(v, y, val_forecasts["control"]),
            waves,
        ),
    }
    if start_files:
        report_card["selected_vs_frozen_anchor"] = report(
            metric(v, y, val_forecasts[best]), metric(v, y, a), waves
        )
    (OUT / (tag + ".json")).write_text(json.dumps(report_card, indent=2) + "\n")
    np.save(OUT / (tag + "-val.npy"), val_forecasts[best])
    test, g, simple = inputs("test")
    n = test["M"].to_numpy()
    a = (
        np.load(start_files.format(split="test"))
        if start_files
        else np.zeros(n.sum(), "f4")
    )
    X = simple if train_fallback else center(a[:, None], n)
    if best == "semantic":
        X = np.column_stack([X, g])
    w, alpha = models[best]
    pred = (a + alpha * (X @ w)).astype("f4")
    assert np.isfinite(pred).all()
    np.save(OUT / (tag + "-test.npy"), pred)
    print(tag, best, report_card["comparison"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--anchor", help="Path with {split} placeholder.")
    p.add_argument("--own", action="store_true")
    opt = p.parse_args()
    run(opt.tag, opt.anchor, opt.own)

"""Ablate ID factors in one fixed residual LambdaMART on a strict 20% source model."""

import json

import lightgbm as lgb
import numpy as np
import polars as pl
from experiments.target_040.validation import FIT_END, TUNE_END
from .competition import FLAT, CACHE, OUT, load
from .collaborative import DISK
from .graph_features import BASIC, AGG
from .fit import center, metric, report

SOURCE = CACHE / "dec04_neural/content"


def inputs(split):
    frame = pl.read_parquet(FLAT / split / "feeds.parquet")
    n = frame["M"].to_numpy()
    raw = np.load(SOURCE / ("source-" + split + ".npy"))
    graph = np.load(DISK / (split + "-graph.npy"), mmap_mode="r")
    aff = np.load(DISK / (split + "-affinity.npy"), mmap_mode="r")
    hist = np.load(OUT / (split + "-features.npy"), mmap_mode="r")
    sem = np.load(OUT / (split + "-semantic.npy"), mmap_mode="r")
    nums = np.column_stack([load(split, "cand_f" + str(j)) for j in range(1, 6)])
    common = np.column_stack(
        [
            raw,
            center(raw[:, None], n),
            nums,
            center(nums, n),
            load(split, "cand_category_id"),
            np.repeat(frame["H"].to_numpy(), n),
            np.repeat(n, n),
            hist[:, :4],
            sem,
            graph[:, :2],
            graph[:, len(BASIC) : len(BASIC) + len(AGG)],
        ]
    ).astype("f4")
    x = np.column_stack(
        [common, graph[:, 2], graph[:, len(BASIC) + len(AGG) :], aff]
    ).astype("f4")
    return frame, raw, x, common.shape[1]


def residual(x, raw, y, n, mask):
    rows = np.repeat(mask, n)
    d = lgb.Dataset(x[rows], label=y[rows], group=n[mask], init_score=raw[rows])
    param = {
        "objective": "lambdarank",
        "metric": "None",
        "lambdarank_truncation_level": 40,
        "num_leaves": 15,
        "learning_rate": 0.028,
        "min_data_in_leaf": 1500,
        "max_bin": 95,
        "lambda_l2": 15,
        "num_threads": 2,
        "force_col_wise": True,
        "verbosity": -1,
        "seed": 20261204,
        "deterministic": True,
    }
    return lgb.train(param, d, 80)


def main():
    v, a, x, p = inputs("val")
    n = v["M"].to_numpy()
    u = v["user_id"].to_numpy()
    f = v["feed_id"].to_numpy()
    y = load("val", "cand_target")
    ts = v["timestamp"].to_numpy()
    first = ts <= FIT_END
    early = (ts > FIT_END) & (ts <= TUNE_END)
    late = ts > TUNE_END
    waves = {"all": np.ones_like(first), "early": early, "late": late, "fit_oof": first}
    test = pl.read_parquet(FLAT / "test" / "feeds.parquet")
    tu = test["user_id"].to_numpy()
    ban = np.r_[tu, u[~first]]
    fit = first & ~np.isin(u, ban[ban > 0])
    fold = np.where(u > 0, u, f) % 5
    er = np.repeat(early, n)
    ev = v.filter(pl.Series(early))
    base = metric(v, y, a)
    payload = {
        "source": str(SOURCE),
        "train_roster": str(DISK / "receipt.json"),
        "source_scores": {k: float(base[m].mean()) for k, m in waves.items()},
        "fit_feeds": int(fit.sum()),
        "arms": {},
    }
    models = {}
    chosen = {}
    outs = {}
    for tag, ncol in [("content", p), ("hybrid", x.shape[1])]:
        xx = np.ascontiguousarray(x[:, :ncol])
        main = residual(xx, a, y, n, fit)
        pred = np.empty(len(y), "f4")
        held_rows = np.repeat(~first, n)
        pred[held_rows] = main.predict(xx[held_rows], num_threads=2)
        print(tag, "fit main", flush=True)
        for k in range(5):
            model = residual(xx, a, y, n, fit & (fold != k))
            held = np.repeat(first & (fold == k), n)
            pred[held] = model.predict(xx[held], num_threads=2)
        screen = {
            alpha: float(metric(ev, y[er], a[er] + alpha * pred[er]).mean())
            for alpha in (0.0, 0.25, 0.5, 1.0)
        }
        alpha = max(screen, key=screen.get)
        score = (a + alpha * pred).astype("f4")
        outs[tag] = score
        models[tag] = (main, ncol, alpha)
        chosen[tag] = screen[alpha]
        payload["arms"][tag] = {
            "screen_early": screen,
            "selected_weight": alpha,
            "reports": report(metric(v, y, score), base, waves),
        }
        print(tag, payload["arms"][tag], flush=True)
    best = max(chosen, key=chosen.get)
    payload["selected_on_early"] = best
    payload["hybrid_vs_content"] = report(
        metric(v, y, outs["hybrid"]), metric(v, y, outs["content"]), waves
    )
    (OUT / "hybridtree.json").write_text(json.dumps(payload, indent=2) + "\n")
    np.save(OUT / "hybridtree-val.npy", outs[best])
    del v, x, xx
    _, a, xt, _ = inputs("test")
    m, ncol, alpha = models[best]
    score = (a + alpha * m.predict(xt[:, :ncol], num_threads=2)).astype("f4")
    assert np.isfinite(score).all()
    np.save(OUT / "hybridtree-test.npy", score)
    m.save_model(str(OUT / "hybridtree.lgb"))
    print("released", best, flush=True)


if __name__ == "__main__":
    main()

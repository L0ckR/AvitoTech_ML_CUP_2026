"""Train physical-feature LambdaMART models from scratch, adding one of three historical representations."""

import gc
from pathlib import Path
import lightgbm as lgb
import numpy as np
from avito_ranker.data.flatten import (
    read_flat,
    read_feeds,
    rows_of_feeds,
    read_item_embeddings,
)
from avito_ranker.features.names import FEED_CONTEXT_INPUTS
from avito_ranker.features.store import load_input
from ..dec04_readout.ridge import zscore
from ..dec05_e125_packed.panel import json_out
from ..dec05_global_panel.train import CONFIG
from ..dec05_teacher_gate.offset_pool import exposure
from ..fdx_pilot.train import write_array
from .corpus import OUT, D, NC
from .pretrain import NAMES, TARGETS, encoded

PLAIN = [
    *[f"f{i}" for i in range(1, 6)],
    *[f"f{i}_within" for i in range(1, 6)],
    "category",
    "log_size",
    "log_history",
    "user_cos",
    "item_log_norm",
    "recent_centroid_cos",
    "older_centroid_cos",
    "recent_class_mass",
    "older_class_mass",
    "recent_category_mass",
    "older_category_mass",
    *[t + "_event_prior" for t in TARGETS],
    *FEED_CONTEXT_INPUTS,
]
EXTRA = [
    f"{length}_{target}_{kind}"
    for length in ("recent", "all")
    for target in TARGETS
    for kind in ("raw", "relative", "category", "within_category")
]
MODES = ("plain", *NAMES)


def metadata(tag):
    if tag == "source":
        with np.load(OUT / "roster.npz") as data:
            ids = data["source"]
        return "train", read_feeds("train")[ids], ids
    tab = read_feeds(tag)
    return tag, tab, np.arange(len(tab))


def normalized(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-8)


def make(tag, mat):
    s, t, ids = metadata(tag)
    n = t["M"].to_numpy().astype("i8")
    o = n.cumsum() - n
    h = t["H"].to_numpy()
    raw = t["cand_off"].to_numpy()
    ho = t["hist_off"].to_numpy()
    c = np.load(OUT / f"{tag}-code.npy")
    cc = c // (D + 1)
    with np.load(OUT / f"{tag}-history.npz") as a:
        hist = a["code"]
    flat = [read_flat(s, f"cand_f{i}") for i in range(1, 6)]
    ctx = [load_input(s, u) for u in FEED_CONTEXT_INPUTS]
    emb = read_item_embeddings(s)
    ui = read_flat(s, "user_emb")
    ci = read_flat(s, "cand_emb_idx")
    hi = read_flat(s, "hist_emb_idx")
    dims = {"plain": len(PLAIN), **{k: len(EXTRA) for k in NAMES}}
    X = {
        k: np.lib.format.open_memmap(
            OUT / f"{tag}-{k}.pending", mode="w+", dtype="f4", shape=(int(n.sum()), dim)
        )
        for k, dim in dims.items()
    }
    for i in range(0, len(n), 256):
        q = np.arange(i, min(len(n), i + 256))
        m = n[q]
        g = np.repeat(np.arange(len(q)), m)
        rr = rows_of_feeds(raw[q], m)
        sl = slice(o[i], o[i] + len(rr))
        vec = emb[ci[rr].clip(0)].astype("f4")
        norm = np.linalg.norm(vec, axis=1)
        v = vec / norm[:, None].clip(1e-8)
        v[ci[rr] < 0] = 0
        u = normalized(ui[ids[q]].astype("f4"))
        hvec = []
        for start, end in [(0, 8), (8, 32)]:
            lens = np.clip(h[q] - start, 0, end - start)
            rh = rows_of_feeds(ho[q] + start, lens)
            gg = np.repeat(np.arange(len(q)), lens)
            vv = normalized(emb[hi[rh].clip(0)].astype("f4"))
            vv[hi[rh] < 0] = 0
            mean = np.zeros_like(u)
            np.add.at(mean, gg, vv)
            hvec.append(normalized(mean))
        priors = {t: mat[t + "_prior"] for t in TARGETS}
        xx = [k[rr].astype("f4") for k in flat]
        prior_hist = {}
        latent = {name: [] for name in NAMES}
        codes = c[sl]
        cat = cc[sl]
        for key, width in [("recent", 8), ("all", 32)]:
            sparse = encoded(hist[q, :width])
            xp = sparse.toarray()
            prior_hist[key] = (xp[g, codes], xp.reshape(-1, NC, D + 1).sum(2)[g, cat])
            for ta in TARGETS:
                for name in NAMES:
                    p = sparse @ mat[f"{ta}_{name}"] + mat[f"{ta}_{name}_bias"]
                    score = p[g, codes]
                    prior = priors[ta][codes]
                    pc = p.reshape(-1, NC, D + 1).sum(2)[g, cat]
                    latent[name].extend(
                        [
                            score,
                            np.arcsinh(score / (prior + 0.0001)),
                            pc,
                            score / (abs(pc) + 0.002),
                        ]
                    )
        cn = np.einsum("nc,nc->n", v, u[g])
        value = np.column_stack(
            [
                *xx,
                *[zscore(np.nan_to_num(f, nan=0, posinf=0, neginf=0), m) for f in xx],
                cat,
                np.log1p(m)[g],
                np.log1p(h[q])[g],
                cn,
                np.log1p(np.where(ci[rr] < 0, 0, norm)),
                *[np.einsum("nc,nc->n", v, vv[g]) for vv in hvec],
                prior_hist["recent"][0],
                prior_hist["all"][0],
                prior_hist["recent"][1],
                prior_hist["all"][1],
                *[np.log1p(1e5 * priors[ta][codes]) for ta in TARGETS],
                *[arr[rr] for arr in ctx],
            ]
        )
        value[np.isinf(value)] = np.nan
        X["plain"][sl] = value
        for name in NAMES:
            X[name][sl] = np.column_stack(latent[name])
            assert np.isfinite(X[name][sl]).all()
    for k, out in X.items():
        out.flush()
        (OUT / f"{tag}-{k}.pending").replace(OUT / f"{tag}-{k}.npy")
    print("features", tag, len(n), n.sum(), flush=True)


def loadx(tag, mode, r):
    a = np.load(OUT / f"{tag}-plain.npy", mmap_mode="r")[r]
    if mode == "plain":
        return a
    b = np.load(OUT / f"{tag}-{mode}.npy", mmap_mode="r")[r]
    return np.column_stack((a, b))


def run():
    if (OUT / "training.json").exists():
        return
    with np.load(OUT / "maps.npz") as z:
        maps = {k: z[k] for k in z.files}
    for tag in ("source", "val", "test"):
        if not (OUT / f"{tag}-conditional.npy").exists():
            make(tag, maps)
    del maps
    gc.collect()
    ss, t, ids = metadata("source")
    n = t["M"].to_numpy().astype("i8")
    o = n.cumsum() - n
    g = np.repeat(np.arange(len(n)), n)
    rr = rows_of_feeds(t["cand_off"].to_numpy(), n)
    y = read_flat(ss, "cand_target")[rr]
    with np.load(OUT / "roster.npz") as z:
        fit = np.flatnonzero(z["fit"])
        hold = np.flatnonzero(~z["fit"])
        role = (~z["fit"]).astype("i4")
        prob = z["prob"]
    pos = exposure(t, role, prob, n, o, g)
    inc = rows_of_feeds(o[fit], n[fit])
    rows = rows_of_feeds(o[hold], n[hold])
    conf = {**CONFIG, "feature_fraction": 1.0, "num_leaves": 45}
    rounds = 96
    rep = dict(
        params=conf,
        rounds=rounds,
        physical=PLAIN,
        additional=EXTRA,
        supervised_train_feeds=len(fit),
        supervised_train_rows=len(inc),
        holdout_feeds=len(hold),
        distinct_predictor_inputs="no trained ranker, no native predictions, no external donor table",
    )
    for mode in MODES:
        dst = OUT / f"{mode}.lgb"
        if not dst.exists():
            X = loadx("source", mode, inc)
            ds = lgb.Dataset(
                X,
                label=y[inc],
                init_score=pos[inc],
                group=n[fit],
                feature_name=PLAIN if mode == "plain" else PLAIN + EXTRA,
            )
            model = lgb.train(conf, ds, num_boost_round=rounds)
            model.save_model(str(dst.with_suffix(".pending")))
            dst.with_suffix(".pending").replace(dst)
            del model, ds, X
            gc.collect()
        model = lgb.Booster(model_file=str(dst))
        for tag in ("source", "val", "test"):
            if (OUT / f"score-{mode}-{tag}.npy").exists():
                continue
            sz = (
                len(rows)
                if tag == "source"
                else len(np.load(OUT / f"{tag}-code.npy", mmap_mode="r"))
            )
            pred = np.empty(sz, "f4")
            for i in range(0, sz, 100000):
                sl = slice(i, min(i + 100000, sz))
                r = rows[sl] if tag == "source" else sl
                pred[sl] = model.predict(loadx(tag, mode, r), num_threads=2)
            assert np.isfinite(pred).all()
            write_array(OUT / f"score-{mode}-{tag}.npy", pred)
        print("ranker finished", mode, flush=True)
    for p in (OUT / "training.json", Path(__file__).with_name("training.json")):
        json_out(p, rep)


if __name__ == "__main__":
    run()

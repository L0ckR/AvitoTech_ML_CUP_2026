"""One regularized listwise or pairwise Newton update from frozen FDX candidate tokens."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import polars as pl
from avito_ranker.metrics import ndcg_per_feed
from experiments.target_040 import validation
from experiments.target_040.aligned_history.compare import bootstrap

CACHE = Path(".cache/target040")
FLAT = CACHE / "reference-inputs/flat"
HOST = Path("/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026")
SOURCE = HOST / "dec04_readout"
BASE = HOST / "dec04_ensemble/historical"
OUT = SOURCE / "newton"
TRUST = 0.0


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def zscore(score, sizes):
    start = sizes.cumsum() - sizes
    mean = np.repeat(np.add.reduceat(score.astype("f8"), start) / sizes, sizes)
    centered = score - mean
    std = np.sqrt(np.add.reduceat(centered**2, start) / sizes)
    return (centered / np.repeat(np.maximum(std, 1.0e-5), sizes)).astype("f4")


def arrays(split, *, rank_conditional=True):
    frame = pl.read_parquet(FLAT / split / "feeds.parquet")
    n = frame["M"].to_numpy()
    raw = np.load(CACHE / "fdx-pilot-all" / f"fdx-{split}.npy")
    fpath = SOURCE / f"fdx-{split}.npy"
    tok = np.load(fpath, mmap_mode="r")
    return frame, raw, token_features(tok, raw, n, rank_conditional=rank_conditional)


def token_features(tok, raw, n, *, rank_conditional=True):
    assert tok.shape == (len(raw), 116)
    local = zscore(raw, n)
    if np.corrcoef(local, zscore(tok[:, 0], n))[0, 1] < 0.975:
        raise ValueError(
            "FDX token roster or domain identity does not match stored logits"
        )
    # Four heads, two 56-dimensional domains, and rank-dependent slopes on the first 28 coordinates of each domain.
    D = 4 + 2 * 56 + (2 * 28 if rank_conditional else 0)
    x = np.empty((len(raw), D), "f4")
    for i in range(0, len(raw), 32768):
        sl = slice(i, i + 32768)
        d = tok[sl].astype("f4")
        block = x[sl]
        block[:, :2] = d[:, :2]
        block[:, 2:4] = d[:, 58:60] - d[:, :2]
        block[:, 4:60] = d[:, 2:58]
        block[:, 60:116] = d[:, 60:116] - d[:, 2:58]
        if rank_conditional:
            g = np.tanh(local[sl, None])
            block[:, 116:144] = g * d[:, 2:30]
            block[:, 144:] = g * (d[:, 60:88] - d[:, 2:30])
    assert np.isfinite(x).all() and int(n.sum()) == len(raw)
    return x


def fisher(x, anchor, y, n, keep):
    # A query supplies one unit of gradient and curvature, regardless of length or number of clicks.
    offs = n.cumsum() - n
    selected = np.flatnonzero(keep)
    dim = x.shape[1]
    hess = np.zeros((dim, dim), "f8")
    grad = np.zeros(dim, "f8")
    active = 0
    for p in range(0, len(selected), 384):
        ids = selected[p : p + 384]
        ns = n[ids]
        starts = ns.cumsum() - ns
        rr = np.repeat(offs[ids] - starts, ns) + np.arange(ns.sum())
        xx = x[rr]
        a = anchor[rr]
        target = y[rr].astype("f4")
        count = np.add.reduceat(target, starts)
        valid = count > 0
        prob = np.exp(a - np.repeat(np.maximum.reduceat(a, starts), ns))
        prob /= np.repeat(np.add.reduceat(prob, starts), ns)
        norm_target = target / np.repeat(np.maximum(count, 1), ns)
        wx = prob[:, None] * xx
        mu = np.add.reduceat(wx, starts, axis=0)
        xt = (xx - np.repeat(mu, ns, axis=0)) * np.sqrt(prob * np.repeat(valid, ns))[
            :, None
        ]
        hess += xt.T @ xt
        grad += xx.T @ (norm_target - prob * np.repeat(valid, ns))
        active += int(valid.sum())
    return hess, grad, active


def pair_fisher(x, anchor, y, n, keep):
    start = n.cumsum() - n
    selected = np.flatnonzero(keep)
    dim = x.shape[1]
    h = np.zeros((dim, dim), "f8")
    g = np.zeros(dim, "f8")
    active = 0
    discount = 1.0 / np.log2(2.0 + np.arange(int(n.max())))
    for i in range(0, len(selected), 192):
        positives, negatives, loss_weights = [], [], []
        for f in selected[i : i + 192]:
            sl = slice(start[f], start[f] + n[f])
            scores = anchor[sl]
            pos = np.flatnonzero(y[sl] > 0)
            neg = np.flatnonzero(y[sl] == 0)
            if not len(pos) or not len(neg):
                continue
            rank = np.argsort(np.argsort(-scores, kind="stable"), kind="stable")
            top = np.repeat(pos, len(neg))
            bottom = np.tile(neg, len(pos))
            weight = np.abs(discount[rank[top]] - discount[rank[bottom]])
            # Equal query weights; the ideal DCG is constant within this slate and cancels.
            weight = weight / weight.sum()
            active += 1
            positives.append(top + start[f])
            negatives.append(bottom + start[f])
            loss_weights.append(weight)
        if not positives:
            continue
        top, bottom = np.concatenate(positives), np.concatenate(negatives)
        w = np.concatenate(loss_weights).astype("f4")
        dist = np.clip(anchor[top] - anchor[bottom], -30.0, 30.0)
        wrong = 1.0 / (1.0 + np.exp(dist))
        diff = x[top] - x[bottom]
        g += diff.T @ (w * wrong)
        diff *= np.sqrt(w * wrong * (1.0 - wrong))[:, None]
        h += diff.T @ diff
    return h, g, active


def fit(stats, dim, lam, *, trust=None):
    h, g, _ = stats
    H = h[:dim, :dim]
    ridge = np.maximum(np.diag(H), 1.0e-5 * np.trace(H) / max(dim, 1))
    weight = np.linalg.solve(H + np.diag(lam * ridge), g[:dim])
    trust = TRUST if trust is None else trust
    if trust:
        curvature = np.sqrt(max(float(weight @ H @ weight) / stats[2], 0.0))
        weight *= min(1.0, trust / max(curvature, 1.0e-10))
    return weight.astype("f4")


def score(n, y, s):
    return ndcg_per_feed(s, y, n.cumsum() - n, n)


def combine(base, anchor, x, n, w, beta):
    delta = (x[:, : len(w)] @ w).astype("f4")
    raw = (anchor + delta).astype(
        "f4"
    )  # Control recovers the exact historical file at beta=0.
    mixed = (base + beta * (zscore(raw, n) - zscore(anchor, n))).astype("f4")
    return raw, mixed


def selected_grid(x, a, n, y, fmask, stats, baseline):
    rows = np.repeat(fmask, n)
    xx = x[rows]
    aa = a[rows]
    yy = y[rows]
    ns = n[fmask]
    bb = baseline[rows]
    trial = {
        "family": "identity",
        "dim": 0,
        "lambda": 1.0,
        "beta": 0.0,
        "early": float(score(ns, yy, bb).mean()),
    }
    records = [trial]
    best = trial
    for family, dim in (
        ("heads", 4),
        ("tokens", 116),
        ("rank_conditional", x.shape[1]),
    ):
        for lmb in (0.2, 1.0, 5.0):
            w = fit(stats, dim, lmb)
            raw = aa + xx[:, :dim] @ w
            shift = zscore(raw, ns) - zscore(aa, ns)
            for b in (0.5, 1.0):
                value = float(score(ns, yy, bb + b * shift).mean())
                entry = {
                    "family": family,
                    "dim": dim,
                    "lambda": lmb,
                    "beta": b,
                    "early": value,
                }
                records.append(entry)
                if value > best["early"]:
                    best = entry
    return best, records


def run(objective="listwise"):
    aggregate = fisher if objective == "listwise" else pair_fisher
    OUT.mkdir(exist_ok=True, parents=True)
    v, a, x = arrays("val")
    n = v["M"].to_numpy()
    u = v["user_id"].to_numpy()
    ids = v["feed_id"].to_numpy()
    t = v["timestamp"].to_numpy()
    y = np.load(FLAT / "val/cand_target.npy")
    ft = t <= validation.FIT_END
    early = (t > validation.FIT_END) & (t <= validation.TUNE_END)
    late = t > validation.TUNE_END
    tf = pl.read_parquet(FLAT / "test" / "feeds.parquet")
    tu = tf["user_id"].to_numpy()
    banned = np.r_[tu, u[~ft]]
    forward = ft & ~np.isin(u, banned[banned > 0])
    oof_ok = ~np.isin(u, tu[tu > 0])
    group = np.where(u > 0, u, -1 - ids.astype("i8"))
    fold = pl.Series(group).hash(seed=20261204).to_numpy() % 5
    assert (int(early.sum()), int(late.sum()), int(forward.sum())) == (2069, 4811, 7492)
    basepaths = {
        "forward": BASE / "temporal-val.npy",
        "oof": BASE / "oof-val.npy",
        "test": BASE / "test.npy",
    }
    basehash = {k: digest(p) for k, p in basepaths.items()}
    basef = np.load(basepaths["forward"])
    baseo = np.load(basepaths["oof"])
    for role, src in basepaths.items():
        dst = OUT / ("reference-" + src.name)
        shutil.copyfile(src, dst)
        assert digest(dst) == basehash[role]
    assert all(digest(p) == basehash[k] for k, p in basepaths.items())
    fs = aggregate(x, a, y, n, forward)
    best, trials = selected_grid(x, a, n, y, early, fs, basef)
    cfg = {
        "objective": objective,
        "fisher_step_radius": TRUST,
        "selected": best,
        "trials": trials,
        "forward_fit": int(forward.sum()),
        "reference_sha256": basehash,
        "frozen_train_checkpoint": digest(CACHE / "fdx-pilot-all/fdx.pt"),
        "val_token_sha256": digest(SOURCE / "fdx-val.npy"),
    }
    (OUT / "selection.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print("selection", best, flush=True)
    # The standalone token update is separately chosen on early validation so a zero overlay does not suppress its measurement.
    er = np.repeat(early, n)
    candid = []
    for fam, dim in [("tokens", 116), ("rank_conditional", x.shape[1])]:
        for lmb in (0.2, 1.0, 5.0):
            ww = fit(fs, dim, lmb)
            s = a[er] + x[er, :dim] @ ww
            candid.append((float(score(n[early], y[er], s).mean()), dim, lmb, fam))
    rank, solo_dim, solo_lmb, solo_family = max(candid, key=lambda q: q[0])
    cfg["standalone"] = {
        "family": solo_family,
        "dim": solo_dim,
        "lambda": solo_lmb,
        "early": rank,
    }
    (OUT / "selection.json").write_text(json.dumps(cfg, indent=2) + "\n")
    dim = best["dim"]
    lmb = best["lambda"]
    beta = best["beta"]
    w = fit(fs, dim, lmb) if dim else np.zeros(0, "f4")
    sw = fit(fs, solo_dim, solo_lmb)
    _, forward_mix = combine(basef, a, x, n, w, beta)
    forward_solo = (
        a + x[:, :solo_dim] @ sw
    )  # Rows in the fit period use source alone in forward export; only early/late are evaluated from this file.
    before = np.repeat(ft, n)
    forward_mix[before] = basef[before]
    forward_solo[before] = a[before]
    np.save(OUT / "temporal-val.npy", forward_mix)
    np.save(OUT / "standalone-temporal-val.npy", forward_solo)
    folds = [aggregate(x, a, y, n, oof_ok & (fold == k)) for k in range(5)]
    entire = [sum(s[j] for s in folds) for j in range(3)]
    mix_oof = np.empty_like(a)
    solo_oof = np.empty_like(a)
    ws = []
    sws = []
    fdetails = []
    for k, sub in enumerate(folds):
        stat = [g - h for g, h in zip(entire, sub, strict=True)]
        mask = fold == k
        rr = np.repeat(mask, n)
        w = fit(stat, dim, lmb) if dim else np.zeros(0, "f4")
        ws.append(w)
        sw = fit(stat, solo_dim, solo_lmb)
        sws.append(sw)
        _, mix_oof[rr] = combine(baseo[rr], a[rr], x[rr], n[mask], w, beta)
        solo_oof[rr] = a[rr] + x[rr, :solo_dim] @ sw
        train = oof_ok & ~mask
        assert not np.intersect1d(group[mask], group[train]).size
        fdetails.append(
            {
                "fold": k,
                "held": int(mask.sum()),
                "trained": int(train.sum()),
                "held_fidx_sha256": hashlib.sha256(
                    np.flatnonzero(mask).astype("<i8")
                ).hexdigest(),
            }
        )
    np.save(OUT / "oof-val.npy", mix_oof)
    np.save(OUT / "standalone-oof-val.npy", solo_oof)
    print("OOF complete", flush=True)
    np.savez(
        OUT / "weights.npz",
        overlay=np.array(ws),
        standalone=np.array(sws),
        forward_overlay=fit(fs, dim, lmb) if dim else np.zeros(0, "f4"),
        forward_standalone=fit(fs, solo_dim, solo_lmb),
    )
    del x, v
    report = {"selection": cfg, "folds": fdetails, "metrics": {}}
    official, sha = validation.organizer_scorer(CACHE / "baseline.zip")
    frame = pl.DataFrame({"feed_id": np.repeat(ids, n), "target": y})
    report["official_scorer_sha256"] = sha
    for mode, c, b in [
        ("forward_overlay", forward_mix, basef),
        ("oof_overlay", mix_oof, baseo),
        ("forward_standalone", forward_solo, a),
        ("oof_standalone", solo_oof, a),
    ]:
        p = score(n, y, c)
        bp = score(n, y, b)
        site = {}
        waves = {"early": early, "late": late}
        if mode.startswith("oof"):
            waves["all"] = np.ones_like(ft)
        for name, m in waves.items():
            check = official(
                frame.with_columns(pl.Series("score", c)).filter(
                    pl.Series(np.repeat(m, n))
                )
            )["ndcg"]
            np.testing.assert_allclose(check, p[m].mean(), rtol=0, atol=1.0e-10)
            site[name] = {
                "feeds": int(m.sum()),
                "candidate": check,
                "base": float(bp[m].mean()),
                "delta": float((p - bp)[m].mean()),
                "ci95": bootstrap((p - bp)[m], u[m], ids[m], 20261204),
            }
        report["metrics"][mode] = site
        print(mode, site, flush=True)
    (OUT / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    # The source runs on a separate worker; a resumed test export can be invoked after token publication.
    if (SOURCE / "fdx-test.npy").is_file():
        finalize()


def finalize():
    report = json.loads((OUT / "validation.json").read_text())
    cfg = report["selection"]
    source = SOURCE / "fdx-test.npy"
    b = cfg["selected"]["beta"]
    tf, at, xt = arrays("test")
    n = tf["M"].to_numpy()
    path = OUT / "reference-test.npy"
    assert digest(path) == cfg["reference_sha256"]["test"]
    bt = np.load(path)
    w = np.load(OUT / "weights.npz")
    mixed = []
    solo = []
    for co, cs in zip(w["overlay"], w["standalone"], strict=True):
        _, m = combine(bt, at, xt, n, co, b)
        mixed.append(m)
        solo.append(at + xt[:, : len(cs)] @ cs)
    mt = np.mean(mixed, axis=0, dtype="f8").astype("f4")
    st = np.mean(solo, axis=0, dtype="f8").astype("f4")
    assert (
        mt.shape == st.shape == (2904806,)
        and np.isfinite(mt).all()
        and np.isfinite(st).all()
    )
    np.save(OUT / "test.npy", mt)
    np.save(OUT / "standalone-test.npy", st)
    report["test_token_sha256"] = digest(source)
    report["test_feeds"] = len(n)
    report["test_rows"] = len(mt)
    report["sha256"] = {
        name: digest(OUT / name)
        for name in (
            "oof-val.npy",
            "temporal-val.npy",
            "test.npy",
            "standalone-test.npy",
            "standalone-oof-val.npy",
        )
    }
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print("test released", report["test_rows"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["fit", "test"])
    p.add_argument("--objective", choices=("listwise", "pairwise"), default="listwise")
    p.add_argument(
        "--trust",
        action="store_true",
        help="Limit the per-query Fisher step norm to 0.06, fixed from the training problem.",
    )
    a = p.parse_args()
    if a.objective == "pairwise":
        OUT = SOURCE / "pairwise-newton"
    if a.trust:
        TRUST = 0.06
        OUT = SOURCE / (OUT.name + "-trust")
    run(a.objective) if a.stage == "fit" else finalize()

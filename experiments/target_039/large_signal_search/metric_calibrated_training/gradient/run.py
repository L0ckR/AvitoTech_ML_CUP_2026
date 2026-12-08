"""Project independently audited objective gradients onto the actual frozen r02 readout."""

import argparse
import ctypes
import json
import subprocess
from pathlib import Path

import numpy as np
import polars as pl
import torch

from neural_model import ranking_loss
from ....frozen_readout.measure import ANCHOR
from ....learner.fit import R02, OOF
from ...sequential_transducer.context_readout.fit import make_baseline
from ...target_guided_updates.evaluate import components, digest, official_scorer, FIT_END, TUNE_END
from experiments.neural_fulltrain_20261117.compare import per_feed_ndcg

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-metric-gradient")
CACHE = Path("/tmp/avito-observation-neural-039")
ARMS = (
    "listnet",
    "k_idcg",
    "flat_crossing",
    "current_discount",
    "expected_ndcg",
    "expected_k",
    "expected_first_half_mc",
    "observed_half_1",
    "observed_half_2",
)
GRID = (0.0, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2)
STEPS = 64


def save(path, data):
    tmp = path.with_suffix(".partial.json")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def kernel(b, y, start, f, sigma, samples=STEPS):
    assert samples % 4 == 0
    lib = ctypes.CDLL(str(WORK / "rank.so"))
    fn = lib.rows
    fn.argtypes = [
        ctypes.c_int,
        *([ctypes.c_void_p] * 4),
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    fn.restype = None
    arr = [np.ascontiguousarray(a, dtype=d) for a, d in [(start, "i8"), (f, "i4"), (b, "f8"), (y, "u1")]]
    out = np.zeros((len(b), len(ARMS)), "f8")
    fn(len(f), *[v.ctypes.data for v in arr], sigma, samples, 902611, out.ctypes.data)
    np.testing.assert_allclose(np.add.reduceat(out, start[:-1], axis=0), 0, rtol=0, atol=3e-12)
    return out


def state():
    d, b, fit, prior = make_baseline()
    ff, ii, y, t = (d[k] for k in ("f", "i", "y", "t"))
    a, sz = components(ff)
    cache = (
        pl.read_parquet(CACHE / "validation.parquet", columns=["feed_id", "item_id", "target", "raw"])
        .with_row_index("r")
        .sort("feed_id", "item_id")
    )
    for k, exp in zip(["feed_id", "item_id", "target"], [ff, ii, y]):
        np.testing.assert_array_equal(cache[k], exp)
    checkpoint = torch.load(ANCHOR, map_location="cpu", weights_only=True)
    assert checkpoint["epoch"] == 0
    record = json.loads((ANCHOR.parent / "run.json").read_text())
    assert record["config"]["loss"] == "listnet"
    hidden = np.load(CACHE / "validation.npy", mmap_mode="r")[cache["r"].to_numpy()]
    weights = checkpoint["state_dict"]["head.6.weight"].numpy().ravel()
    bias = float(checkpoint["state_dict"]["head.6.bias"].item())
    native = cache["raw"].to_numpy()
    err = np.max(np.abs(hidden @ weights + bias - native))
    assert err < 2e-5
    adapted = np.empty(len(ii), "f4")
    before = t <= FIT_END
    for m, path in [
        (before, OOF / "oof_nn_seed-666.parquet"),
        (~before, R02 / "seed-666/validation_predictions.parquet"),
    ]:
        rows = pl.read_parquet(path).sort("feed_id", "item_id")
        for k, exp in zip(["feed_id", "item_id", "target"], [ff, ii, y]):
            np.testing.assert_array_equal(rows[k], exp[m])
        adapted[m] = rows["score"].to_numpy()
    masks = dict(
        fit=fit[a], cal=d["prior"][a], early=(t[a] > FIT_END) & (t[a] <= TUNE_END), late=t[a] > TUNE_END
    )
    src = dict(
        checkpoint_sha256=digest(ANCHOR),
        checkpoint_epoch=int(checkpoint["epoch"]),
        adapter_selected_epoch=record["selected_epoch"],
        loss=record["config"]["loss"],
        batch_size=record["config"]["batch_size"],
        all_row_logit_max_error=float(err),
        actual_archived_model_source_sha256=record["source_sha256"]["neural_model.py"],
        n_candidates=len(ii),
        n_feeds=len(a),
        width=hidden.shape[1],
        fit_masks={k: int(m.sum()) for k, m in masks.items()},
    )
    assert list(src["fit_masks"].values()) == [5006, 2524, 2069, 4811]
    return hidden, dict(native=native, adapted=adapted, incumbent=b), ff, ii, y, masks, np.r_[a, len(ff)], src


def rms(v, starts, which):
    a = starts[:-1]
    sz = np.diff(starts)
    v = np.asarray(v, "f8")
    return float(
        np.sqrt(np.mean((np.add.reduceat(v * v, a) / sz - (np.add.reduceat(v, a) / sz) ** 2)[which]))
    )


def fit_metric(x, starts, fit):
    cov = np.zeros((x.shape[1], x.shape[1]), "f8")
    aa = starts[:-1]
    nn = np.diff(starts)
    for begin in range(0, len(aa), 256):
        end = min(begin + 256, len(aa))
        take = fit[begin:end]
        sl = slice(aa[begin], starts[end])
        valid = np.repeat(take, nn[begin:end])
        n = nn[begin:end][take]
        if not len(n):
            continue
        z = np.asarray(x[sl][valid], "f8")
        a = np.r_[0, n.cumsum()[:-1]]
        z -= np.repeat(np.add.reduceat(z, a, axis=0) / n[:, None], n, axis=0)
        z /= np.repeat(np.sqrt(n), n)[:, None]
        cov += z.T @ z
    cov /= fit.sum()
    val, U = np.linalg.eigh(cov)
    reg = 0.1 * val.mean()
    inv = (U * (1 / (val + reg))) @ U.T
    return cov, inv, reg


def cos(a, b):
    return float(a @ b / max(1e-80, np.linalg.norm(a) * np.linalg.norm(b)))


def grads_per_feed(grads, x, starts):
    out = np.empty((len(starts) - 1, grads.shape[1], x.shape[1]), "f8")
    for f, (a, e) in enumerate(zip(starts[:-1], starts[1:])):
        out[f] = grads[a:e].T @ x[a:e]
    return out


def diagnostic(g, v, sc, yy, starts, mask, whiten):
    a = starts[:-1]
    sz = np.diff(starts)
    k = np.add.reduceat(yy, a)
    row = np.repeat(mask, sz)
    idx = np.flatnonzero(mask)
    ff = np.repeat(np.arange(len(sz)), sz)
    ranks = np.empty(len(sc), np.int32)
    order = np.lexsort((yy, -sc, ff))
    ranks[order] = 1 + np.arange(len(sc)) - np.repeat(a, sz)
    primary = (0, 1, 2, 3, 4, 5)
    pi = [ARMS[j] for j in primary]
    dr = {}
    mass = np.add.reduceat(np.abs(g), a, axis=0)

    def strata(m):
        return dict(
            feeds=int(np.sum(m & mask)),
            feed_fraction=float(np.sum(m & mask) / mask.sum()),
            row_gradient_L1_fraction=dict(
                zip(pi, (mass[m & mask].sum(0) / mass[mask].sum(0).clip(1e-80))[list(primary)].tolist())
            ),
        )

    dr["by_labels"] = {name: strata(m) for name, m in [("1", k == 1), ("2", k == 2), ("3plus", k >= 3)]}
    dr["by_size"] = {
        name: strata(m)
        for name, m in [("le50", sz <= 50), ("51-119", (sz >= 51) & (sz < 120)), ("120plus", sz >= 120)]
    }
    for j in primary:
        gm = np.abs(g[:, j])
        dr[ARMS[j]] = dict(
            top1_mass_fraction=float(gm[row & (ranks == 1)].sum() / gm[row].sum()),
            top10_mass_fraction=float(gm[row & (ranks <= 10)].sum() / gm[row].sum()),
            positive_mass_fraction=float(gm[row & (yy > 0)].sum() / gm[row].sum()),
            effective_feeds=float(mass[mask, j].sum() ** 2 / (mass[mask, j] @ mass[mask, j])),
            top_decile_of_feeds_share=float(
                np.sort(mass[mask, j])[-int(np.ceil(mask.sum() * 0.1)) :].sum() / mass[mask, j].sum()
            ),
        )
    # Fixed positive partition only among multi-positive feeds. Both estimates use original k and original IDCG.
    multi = mask & (k > 1)
    h1, h2 = v[multi, 7].mean(0), v[multi, 8].mean(0)
    dr["multi_label_split"] = dict(
        feeds=int(multi.sum()),
        raw_readout_cos=cos(h1, h2),
        regularized_white_readout_cos=cos(h1 @ whiten, h2 @ whiten),
    )
    g1 = v[mask, 6].mean(0)
    g2 = 2 * v[mask, 4].mean(0) - g1
    dr["mc_separate_halves_readout_cos"] = cos(g1 @ whiten, g2 @ whiten)
    rng = np.random.default_rng(720596)
    vals = []
    for _ in range(20):
        use = rng.permutation(idx)
        left, right = np.array_split(use, 2)
        lg = v[left][:, list(primary)].mean(0) @ whiten
        rg = v[right][:, list(primary)].mean(0) @ whiten
        vals.append([cos(ll, rr) for ll, rr in zip(lg, rg)])
    dr["independent_feed_halves_median_cos"] = dict(zip(pi, np.median(vals, 0).tolist()))
    return dr


def fit(name):
    x, anchors, ff, ii, y, masks, starts, receipt = state()
    score = np.asarray(anchors[name], dtype="f8")
    a = starts[:-1]
    sz = np.diff(starts)
    fit = masks["fit"]
    scale = rms(score, starts, fit)
    sigma = 0.25 * scale
    grad = kernel(score, y, starts, ff[a], sigma)
    sl = slice(a[0], starts[1])
    tb = torch.tensor(score[sl][None].astype("f4"), requires_grad=True)
    yt = torch.tensor(y[sl][None])
    pad = torch.zeros_like(yt, dtype=torch.bool)
    loss = ranking_loss(tb, yt, pad, kind="listnet")
    loss.backward()
    np.testing.assert_allclose(-tb.grad.numpy()[0], grad[sl, 0], atol=2e-7, rtol=1e-6)
    cov, inv, reg = fit_metric(x, starts, fit)
    eig, U = np.linalg.eigh(inv)
    whiten = (U * np.sqrt(eig)) @ U.T
    per = grads_per_feed(grad, x, starts)
    primary = list(range(6))
    vg = {k: per[m, :6, :].mean(0) for k, m in masks.items()}
    fixed = {}
    signals = {}
    for j in primary:
        w = inv @ vg["fit"][j]
        norm = np.sqrt(w @ cov @ w)
        w *= scale / norm
        s = x @ w
        s -= np.repeat(np.add.reduceat(s, a) / sz, sz)
        signals[ARMS[j]] = s
        fixed[ARMS[j]] = dict(weights=w.tolist())
    np.savez(WORK / (name + "-stage.npz"), score=score, **signals)
    cal = np.repeat(masks["cal"], sz)
    base_cal = per_feed_ndcg(ff[cal], y[cal], score[cal].astype("f4"))[1].mean()
    for arm, v in fixed.items():
        nd = [
            float(
                per_feed_ndcg(ff[cal], y[cal], (score[cal] + alpha * signals[arm][cal]).astype("f4"))[
                    1
                ].mean()
            )
            for alpha in GRID
        ]
        v.update(alpha=GRID[int(np.argmax(nd))], calibration_delta=(np.asarray(nd) - base_cal).tolist())
    save(
        HERE / (name + "-frozen.json"),
        dict(
            inputs=receipt,
            sigma=sigma,
            scale=scale,
            ridge=float(reg),
            mc_samples=STEPS,
            grid=GRID,
            arms=fixed,
        ),
    )
    print(name, "FROZEN", [(k, v["alpha"]) for k, v in fixed.items()], flush=True)
    diagnostics = {k: diagnostic(grad, per, score, y, starts, m, whiten) for k, m in masks.items()}
    cosines = {}
    for earlier in ("fit", "cal"):
        for later in ("cal", "early", "late"):
            if earlier == later:
                continue
            first, last = vg[earlier], vg[later]
            cosines[earlier + "-" + later] = {}
            for j, arm in enumerate(ARMS[:6]):
                cosines[earlier + "-" + later][arm] = dict(
                    same_raw=cos(first[j], last[j]),
                    same_whitened=cos(first[j] @ whiten, last[j] @ whiten),
                    toward_expected_whitened=cos(first[j] @ whiten, last[4] @ whiten),
                    coordinate_sign_agreement=float(np.mean(np.sign(first[j]) == np.sign(last[j]))),
                )
    save(HERE / (name + "-gradients.json"), dict(splits=diagnostics, transfer=cosines))
    print(name, "DIAGNOSTICS", flush=True)


def evaluate(name):
    d, b, fit, prior = make_baseline()
    ff, ii, y, t = (d[k] for k in ("f", "i", "y", "t"))
    a, sz = components(ff)
    frozen = json.loads((HERE / (name + "-frozen.json")).read_text())
    data = np.load(WORK / (name + "-stage.npz"))
    s = data["score"].astype("f8")
    res = {}
    judge = official_scorer()
    for wave, mask in [("early", (t > FIT_END) & (t <= TUNE_END)), ("late", t > TUNE_END)]:
        f = ff[mask]
        lab = y[mask]
        a, n = components(f)
        k = np.add.reduceat(lab, a)
        base = s[mask]
        nd0 = per_feed_ndcg(f, lab, base.astype("f4"))[1]
        where = {}
        checks = judge(pl.DataFrame(dict(feed_id=f, target=lab, score=base.astype("f4"))))["ndcg"]
        np.testing.assert_allclose(checks, nd0.mean(), atol=1e-12, rtol=0)
        for arm in ARMS[:6]:
            pred = data[arm][mask].astype("f8")
            alpha = frozen["arms"][arm]["alpha"]
            r = {}
            for typ, w in [("calibrated", alpha), ("unit_1_8", 1 / 8)]:
                new = (base + w * pred).astype("f4")
                nd = per_feed_ndcg(f, lab, new)[1]
                diff = nd - nd0
                oldtop = np.lexsort((lab, -base, f))[a]
                newtop = np.lexsort((lab, -new, f))[a]
                lt = lab[oldtop]
                nt = lab[newtop]
                r[typ] = dict(
                    scale=w,
                    delta=float(diff.mean()),
                    ndcg=float(nd.mean()),
                    helped=int((diff > 1e-12).sum()),
                    harmed=int((diff < -1e-12).sum()),
                    top1_helped=int(((lt == 0) & (nt != 0)).sum()),
                    top1_harmed=int(((nt == 0) & (lt != 0)).sum()),
                    by_positives={
                        v: float(diff[m].mean()) for v, m in [("1", k == 1), ("2", k == 2), ("3+", k >= 3)]
                    },
                    by_length={
                        v: float(diff[m].mean())
                        for v, m in [("<=50", n <= 50), ("51-119", (n > 50) & (n < 120)), ("120+", n >= 120)]
                    },
                )
            where[arm] = r
        res[wave] = dict(feeds=len(a), base=float(nd0.mean()), arms=where)
    save(HERE / (name + "-transfer.json"), res)
    print(
        name,
        "EVALUATION",
        [(k, [round(v["calibrated"]["delta"], 7) for v in r["arms"].values()]) for k, r in res.items()],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["fit", "evaluate"])
    parser.add_argument("anchor", choices=["native", "adapted", "incumbent"])
    args = parser.parse_args()
    WORK.mkdir(exist_ok=True)
    if args.mode == "fit":
        lib = WORK / "rank.so"
        if not lib.exists() or lib.stat().st_mtime_ns < (HERE / "kernel.cpp").stat().st_mtime_ns:
            subprocess.run(
                [
                    "g++",
                    "-O3",
                    "-fopenmp",
                    "-std=c++17",
                    "-shared",
                    "-fPIC",
                    str(HERE / "kernel.cpp"),
                    "-o",
                    str(lib),
                ],
                check=True,
            )
        fit(args.anchor)
    else:
        evaluate(args.anchor)

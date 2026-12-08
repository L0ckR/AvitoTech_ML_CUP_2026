"""Finetune the complete set rankers and replay both official randomized waves by exact key."""

import argparse
import json
import numpy as np
import polars as pl
from .model import torch, SetRanker
from .data import HERE, WORK, RAW_VAL, embeddings, H, NH
from .source import SEED, ARMS
from ..organic_choices.evaluate import baselines
from ..exact_covisits.recent.evaluate import arrays
from ..exact_covisits.recent.release import apply, HERE as COV
from ..choice_expert.evaluate import (
    components,
    ranked_metrics,
    official_scorer,
    calibration,
    FIT_END,
    TUNE_END,
    BINS,
    transfer,
)


def data():
    raw, fit, _, prior, _ = baselines()
    keys, old, new = arrays("val")
    assert keys.cast(raw.select("feed_id", "item_id").schema).equals(
        raw.select("feed_id", "item_id")
    )
    f, t, i, y = [
        raw[k].to_numpy() for k in ("feed_id", "timestamp", "item_id", "target")
    ]
    b = apply(
        prior["choice_release"],
        old,
        new,
        f,
        json.loads((COV / "submission.json").read_text())["calibration"],
    )
    d = (
        pl.scan_parquet(str(RAW_VAL / "impressions/*.parquet"))
        .select(
            "feed_id",
            "item_id",
            "item_id__embedding_idx",
            "category_id",
            "target",
            "user_embedding",
            *(pl.col(k).list.head(NH) for k in H),
        )
        .sort("feed_id")
        .collect()
    )
    cand = (
        d.select(
            "feed_id", "item_id", "item_id__embedding_idx", "category_id", "target"
        )
        .explode("item_id", "item_id__embedding_idx", "category_id", "target")
        .sort("feed_id", "item_id")
    )
    assert (
        cand.select("feed_id", "item_id", "target")
        .cast(raw.select("feed_id", "item_id", "target").schema)
        .equals(raw.select("feed_id", "item_id", "target"))
    )
    st, n = components(f)
    N = len(st)
    assert n.max() <= 300
    pack = {}
    bank = embeddings(RAW_VAL)
    q = np.repeat(np.arange(N), n)
    j = np.arange(len(f)) - st[q]
    xix = cand["item_id__embedding_idx"].to_numpy()
    xv = bank[xix.clip(0)]
    xv[xix < 0] = 0

    def matrix(flat, ix, jj, shape, default):
        a = np.full(shape, default, dtype=flat.dtype)
        a[ix, jj] = flat
        return torch.from_numpy(a).cuda()

    W = int(n.max())
    pack["v"] = matrix(xv, q, j, (N, W, 128), 0)
    pack["c"] = matrix(cand["category_id"].to_numpy(), q, j, (N, W), -2)
    pack["b"] = matrix(b, q, j, (N, W), 0)
    pack["y"] = matrix(y, q, j, (N, W), 0)
    h = (
        d.with_row_index("qid")
        .select("qid", *H)
        .explode(H)
        .filter(pl.col(H[0]).is_not_null())
    )
    hq = h["qid"].to_numpy()
    hs = np.r_[0, np.bincount(hq, minlength=N).cumsum()]
    hidx = h[H[0]].to_numpy()
    hj = np.arange(len(h)) - hs[hq]
    hv = bank[hidx.clip(0)]
    hv[hidx < 0] = 0
    pack["hv"] = matrix(hv, hq, hj, (N, NH, 128), 0)
    pack["hc"] = matrix(h[H[1]].to_numpy(), hq, hj, (N, NH), -2)
    pack["ha"] = matrix(h[H[2]].to_numpy(), hq, hj, (N, NH), -1)
    us = d["user_embedding"].explode().to_numpy().reshape(-1, 128)
    pack["u"] = torch.from_numpy(us.copy()).cuda()
    u = raw["user_id"].to_numpy()[st]
    ts = t[st]
    good = fit[st]
    bound = np.quantile(ts[good], 2 / 3)
    valid = good & (ts > bound)
    train = good & (ts <= bound) & (~np.isin(u, u[valid & (u > 0)]))
    assert (train.sum(), valid.sum()) == (5023, 2507) and not np.intersect1d(
        u[train & (u > 0)], u[valid & (u > 0)]
    ).size
    return dict(
        pack=pack,
        train=np.flatnonzero(train),
        valid_rows=np.repeat(valid, n),
        f=f,
        t=t,
        i=i,
        y=y,
        b=b,
        st=st,
        n=n,
        source_id=d["feed_id"].to_numpy(),
    )


def batches(ix, n, size, seed=None):
    ix = ix.copy()
    rg = np.random.default_rng(seed)
    if seed is not None:
        rg.shuffle(ix)
    else:
        ix = ix[np.argsort(n[ix], kind="stable")]
    out = []
    for k in range(0, len(ix), size * 12):
        group = ix[k : k + size * 12]
        if seed is not None:
            group = group[np.argsort(n[group], kind="stable")]
        out.extend(group[j : j + size] for j in range(0, len(group), size))
    if seed is not None:
        rg.shuffle(out)
    return out


def evaluate_batch(m, P, ix, n):
    w = int(n[ix].max())
    ii = torch.from_numpy(np.asarray(ix, "i8")).cuda()
    c = P["c"][ii, :w]
    x, s, h, b = m.structures(
        P["v"][ii, :w], c, P["hv"][ii], P["hc"][ii], P["ha"][ii], P["u"][ii]
    )
    return (
        m.score(x, s, h, b, True, leave_out=True),
        c >= -1,
        P["y"][ii, :w],
        P["b"][ii, :w],
    )


@torch.inference_mode()
def score(m, D):
    m.eval()
    n = D["n"]
    starts = D["st"]
    out = np.full(len(D["f"]), np.nan, "f4")
    for ix in batches(np.arange(len(n)), n, 56):
        z, mask, y, b = evaluate_batch(m, D["pack"], ix, n)
        s = z[mask].cpu().numpy()
        places = np.concatenate([np.arange(starts[k], starts[k] + n[k]) for k in ix])
        out[places] = s
    assert np.isfinite(out).all()
    return out


def one(D, arm):
    torch.manual_seed(SEED)
    m = SetRanker().cuda()
    m.load_state_dict(torch.load(WORK / (arm + "-action.pt"), weights_only=True))
    out = {"prod": score(m, D)}
    opt = torch.optim.AdamW(m.parameters(), lr=0.0002, weight_decay=0.005)
    traces = []
    for epoch in range(2):
        m.train()
        losslog = []
        for ix in batches(D["train"], D["n"], 36, SEED + epoch):
            z, mask, y, b = evaluate_batch(m, D["pack"], ix, D["n"])
            whole = (b + 0.3 * z).masked_fill(~mask, -1e4)
            loss = -(whole.log_softmax(1) * y).sum(1).div(y.sum(1).clamp_min(1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
            opt.step()
            losslog.append(loss.item())
        traces.append(dict(epoch=epoch, steps=len(losslog), loss=np.mean(losslog)))
    torch.save(m.state_dict(), WORK / (arm + "-random.pt"))
    out["adapted"] = score(m, D)
    np.savez(WORK / (arm + "-scores.npz"), **out)
    (WORK / (arm + "-adapt.json")).write_text(json.dumps(traces, indent=2) + "\n")
    print(arm, traces, flush=True)


def report(D, arms=ARMS, output="results.json"):
    f, t, i, y, b, st, n = [D[k] for k in ("f", "t", "i", "y", "b", "st", "n")]
    sc = {"baseline": b}
    coef = {}
    for arm in arms:
        z = np.load(WORK / (arm + "-scores.npz"))
        for mode, v in z.items():
            tag = arm + "_" + mode
            sc[tag], coef[tag] = calibration(b, v, y, f, D["valid_rows"], st, n)
            sc[tag + "_alone"] = v
    report = {}
    bins = json.loads(BINS.read_text())["bins"]
    judge = official_scorer()
    for wave, sel in [
        ("inner", D["valid_rows"]),
        ("early", (t > FIT_END) & (t <= TUNE_END)),
        ("late", t > TUNE_END),
    ]:
        ff, ii, yy = [a[sel] for a in (f, i, y)]
        _, sz = components(ff)
        m = {}
        for name, pred in sc.items():
            s = pred[sel].astype("f4")
            nd, top = ranked_metrics(s, ff, ii, yy)
            actual = judge(pl.DataFrame(dict(feed_id=ff, target=yy, score=s)))["ndcg"]
            np.testing.assert_allclose(actual, nd.mean(), atol=1e-12, rtol=0)
            m[name] = nd, top
        res = {}
        for key, (v, top) in m.items():
            delta = v - m["baseline"][0]
            res[key] = dict(
                ndcg=float(v.mean()),
                delta=float(delta.mean()),
                weighted_delta=transfer(delta, sz, bins),
                first_fixed=int(((yy[top] > 0) & (yy[m["baseline"][1]] == 0)).sum()),
                first_lost=int(((yy[top] == 0) & (yy[m["baseline"][1]] > 0)).sum()),
                lengths={
                    name: float(delta[include].mean())
                    for name, include in [
                        ("short", sz <= 50),
                        ("mid", (sz >= 51) & (sz <= 119)),
                        ("long", sz >= 120),
                    ]
                },
            )
            if key.startswith(("real_", "close_real_")):
                source = "close_real" if key.startswith("close_real_") else "real"
                for control in ["direct", source.replace("real", "sham")]:
                    res[key]["delta_vs_" + control] = float(
                        (v - m[key.replace(source + "_", control + "_")][0]).mean()
                    )
        report[wave] = dict(feeds=len(sz), rows=len(ff), models=res)
    results = dict(
        weights=coef,
        public_reference=0.3727161009,
        random_train=len(D["train"]),
        random_calib=int(D["valid_rows"][st].sum()),
        model_selection="No tuning on either wave. prod is secondary frozen-before-adaptation readout.",
        waves=report,
    )
    (HERE / output).write_text(json.dumps(results, indent=2) + "\n")
    print(
        {w: val["models"][arms[0] + "_adapted"] for w, val in report.items()},
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arms", nargs="*", default=ARMS)
    a = p.parse_args()
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(2)
    d = data()
    for arm in a.arms:
        one(d, arm)
    arms = (
        ["close_real", "close_sham", "direct"]
        if any(arm.startswith("close_") for arm in a.arms)
        else ARMS
    )
    if all((WORK / (arm + "-scores.npz")).exists() for arm in arms):
        report(
            d,
            arms,
            "nearby-results.json" if arms[0] == "close_real" else "results.json",
        )


if __name__ == "__main__":
    main()

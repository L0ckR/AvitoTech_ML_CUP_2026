"""Score every item against the buyer's real older item history using content-only towers."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from .data import HERE, WORK
from .train import unit, project
from ..market.graph import RAW_VAL, embeddings
from ..exact_covisits.recent.evaluate import arrays
from ..exact_covisits.recent.release import HERE as COV, apply
from ..organic_choices.evaluate import baselines
from ..choice_expert.evaluate import (
    FIT_END,
    TUNE_END,
    components,
    ranked_metrics,
    official_scorer,
    BINS,
    transfer,
)
from ..cross_category_audience.evaluate import combine

KEY = ["feed_id", "item_id"]
NAMES = ["raw", "real", "sham"]
FEATURES = ["history_all", "recent16"]


def query(root, labels=True):
    fields = [
        "feed_id",
        "item_id",
        "item_id__embedding_idx",
        "history__item_id",
        "history__item_id__embedding_idx",
    ]
    if labels:
        fields.append("target")
    d = pl.read_parquet(str(root / "impressions/*.parquet"), columns=fields).sort(
        "feed_id"
    )
    lists = d.select(
        "feed_id", "item_id", "item_id__embedding_idx", *(["target"] if labels else [])
    ).explode("item_id", "item_id__embedding_idx", *(["target"] if labels else []))
    n = np.asarray(d["item_id"].list.len())
    hs = d.select(
        pl.col(c).list.head(256)
        for c in ["history__item_id", "history__item_id__embedding_idx"]
    )
    h = np.asarray(hs["history__item_id"].list.len())
    hs = hs.filter(pl.col("history__item_id").list.len() > 0)
    hi = hs["history__item_id"].explode().to_numpy()
    hx = hs["history__item_id__embedding_idx"].explode().to_numpy()
    ti = lists["item_id"].to_numpy()
    tx = lists["item_id__embedding_idx"].to_numpy()
    assert h.sum() == len(hi) == len(hx) and n.sum() == len(lists)
    return (
        lists.select(*KEY, *(["target"] if labels else [])),
        (np.r_[0, n.cumsum()], np.r_[0, h.cumsum()]),
        (ti, hi),
        (tx, hx),
    )


def content_projection(raw, ix, model, arm, side, device):
    out = np.zeros(
        (
            len(ix) + 1,
            128 if arm == "raw" else 64 if not isinstance(model, dict) else 48,
        ),
        dtype="f4",
    )
    for j in range(0, len(ix), 32768):
        take = ix[j : j + 32768]
        u = raw[take]
        if arm == "raw":
            v = unit(u)
        elif isinstance(model, dict):
            v = project(unit(u), model, arm, side)
        else:
            import torch

            with torch.no_grad():
                v = (
                    model.encode(
                        torch.from_numpy(u).to(device), 0 if side == "x" else 1
                    )
                    .cpu()
                    .numpy()
                )
        if arm != "raw":
            v[~u.any(axis=1)] = 0.0
        out[j + 1 : j + 1 + len(take)] = v
    return out


def load_model(tag, arm, device):
    if arm == "raw":
        return None
    if tag.startswith(("neural", "direction")):
        import torch
        from .network import Towers

        m = Towers().to(device).eval()
        m.load_state_dict(
            torch.load(
                WORK / tag[:-1] / f"{arm}-{tag[-1]}.pt",
                weights_only=True,
                map_location=device,
            )
        )
        return m
    return dict(np.load(WORK / tag / "weights.npz"))


def signals(root, labels, tag, device):
    if tag.startswith(("neural", "direction")):
        import torch

        torch.set_num_threads(2)
    keys, (co, ho), (ci, hi), (cx, hx) = query(root, labels)
    raw = embeddings(root)
    lists = [v[v >= 0] for v in (cx, hx)]
    tu, hu = (np.unique(a) for a in lists)
    targets = np.zeros(len(raw) + 1, "i4")
    targets[tu + 1] = np.arange(len(tu)) + 1
    roots = np.zeros(len(raw) + 1, "i4")
    roots[hu + 1] = np.arange(len(hu)) + 1
    cx = targets[cx + 1]
    hx = roots[hx + 1]
    age = np.arange(256)
    weight0 = np.exp(-np.log(2) * age / 32).astype("f4")
    out = {}
    for arm in NAMES:
        m = load_model(tag, arm, device)
        cvec = content_projection(raw, tu, m, arm, "y", device)
        hvec = content_projection(raw, hu, m, arm, "x", device)
        if tag.startswith("direction") and arm != "raw":
            cvec = np.concatenate(
                [cvec, content_projection(raw, tu, m, arm, "x", device)], axis=1
            )
            hvec = np.concatenate(
                [hvec, -content_projection(raw, hu, m, arm, "y", device)], axis=1
            )
        allv = np.zeros(len(keys), "f4")
        short = np.zeros_like(allv)
        for q in range(len(co) - 1):
            c = slice(co[q], co[q + 1])
            h = slice(ho[q], ho[q + 1])
            if ho[q] == ho[q + 1]:
                continue
            x = hvec[hx[h]]
            v = cvec[cx[c]]
            d = v @ x.T
            ok = (
                (ci[c, None] != hi[h][None, :])
                & (ci[c, None] > 0)
                & (hi[h][None, :] > 0)
                & (cx[c, None] > 0)
                & (hx[h][None, :] > 0)
            )
            ok &= np.any(x != 0, axis=1)[None, :] & np.any(v != 0, axis=1)[:, None]
            valid = ok * weight0[: len(x)]
            mass = np.sum(valid, axis=1)
            allv[c] = np.where(
                mass > 0,
                0.12
                * np.log(
                    np.maximum((np.exp(d / 0.12) * valid).sum(1), 1e-20)
                    / mass.clip(1e-20)
                ),
                0.0,
            )
            k = min(16, len(x))
            d16 = np.where(ok[:, :k], d[:, :k], -np.inf).max(axis=1)
            short[c] = np.where(np.isfinite(d16), d16, 0.0)
        out[arm] = (allv, short)
        print("scored", arm, len(keys), flush=True)
        del cvec, hvec
    frame = keys.with_columns(
        *[
            pl.Series(arm + "_" + col, values[j])
            for arm, values in out.items()
            for j, col in enumerate(FEATURES)
        ]
    )
    return frame.sort(KEY)


def scores(tag, device):
    d = WORK / tag
    d.mkdir(exist_ok=True)
    cached = d / "val-scores2.parquet"
    if not cached.exists():
        signals(RAW_VAL, True, tag, device).write_parquet(cached)
    v = pl.read_parquet(cached)
    raw, use, _, base, _ = baselines()
    keys, old, new = arrays("val")
    assert keys.cast(raw.select(KEY).schema).equals(raw.select(KEY))
    assert (
        v.select(*KEY, "target")
        .cast(raw.select(*KEY, "target").schema)
        .equals(raw.select(*KEY, "target"))
    )
    f, i, t, y = (
        raw[c].to_numpy() for c in ["feed_id", "item_id", "timestamp", "target"]
    )
    b = apply(
        base["choice_release"],
        old,
        new,
        f,
        json.loads((COV / "submission.json").read_text())["calibration"],
    )
    st, n = components(f)
    cut = int(np.median(t[st][use[st]]))
    bins = json.loads(BINS.read_text())["bins"]
    base_signals = [v["raw_" + c].to_numpy() for c in FEATURES]
    dct = {"raw": base_signals}
    for arm in ("real", "sham"):
        dct[arm] = base_signals + [v[arm + "_" + c].to_numpy() for c in FEATURES]
    if tag != "pilot16":
        x, y0 = base_signals
        scaled = np.clip(b.astype("f8"), -4, 4)
        design = np.column_stack(
            [
                np.ones(len(b)),
                x,
                y0,
                x * x,
                y0 * y0,
                x * y0,
                scaled,
                scaled**2,
                x * scaled,
                y0 * scaled,
                (x == 0).astype(float),
                (y0 == 0).astype(float),
            ]
        )
        for arm in ("real", "sham"):
            vals = np.column_stack([v[arm + "_" + c].to_numpy() for c in FEATURES])
            explained = np.linalg.lstsq(design[use], vals[use], rcond=1e-7)[0]
            rem = vals - design @ explained
            dct[arm + "_only"] = [vals[:, j] for j in range(2)]
            dct[arm + "_residual"] = [rem[:, j] for j in range(2)]
    weights = {}
    sc = {"base": b}
    for arm, x in dct.items():
        sc[arm], weights[arm] = combine(b.astype("f8"), x, y, use, f)
    for arm, mask in [("first", use & (t <= cut)), ("second", use & (t > cut))]:
        sc[arm], weights[arm] = combine(b.astype("f8"), dct["real"], y, mask, f)
    out = {}
    judge = official_scorer()
    for wave, sel in [
        ("early", (t > FIT_END) & (t <= TUNE_END)),
        ("late", t > TUNE_END),
    ]:
        ff, ii, yy = (a[sel] for a in (f, i, y))
        st, sz = components(ff)
        ms = {}
        for arm, s in sc.items():
            z = s[sel]
            val, top = ranked_metrics(z, ff, ii, yy)
            check = judge(pl.DataFrame(dict(feed_id=ff, target=yy, score=z)))["ndcg"]
            np.testing.assert_allclose(val.mean(), check, atol=1e-12, rtol=0)
            ms[arm] = (val, top)
        report = {}
        for k, (v, lead) in ms.items():
            ref, rt = ms["base"]
            gain = v - ref
            report[k] = dict(
                ndcg=float(v.mean()),
                delta=float(gain.mean()),
                delta_to_raw=float((v - ms["raw"][0]).mean()),
                delta_to_sham=float((v - ms["sham"][0]).mean()),
                length_reweighted=transfer(gain, sz, bins),
                first_fixed=int(((yy[lead] > 0) & (yy[rt] == 0)).sum()),
                first_lost=int(((yy[lead] == 0) & (yy[rt] > 0)).sum()),
            )
        out[wave] = report
    (HERE / f"{tag}-results.json").write_text(
        json.dumps(dict(calibration=weights, waves=out), indent=2, allow_nan=False)
        + "\n"
    )
    print({k: v["real"] for k, v in out.items()}, flush=True)
    return out


def main():
    c = argparse.ArgumentParser()
    c.add_argument("tag")
    c.add_argument("--device", default="cpu")
    args = c.parse_args()
    scores(args.tag, args.device)


if __name__ == "__main__":
    main()

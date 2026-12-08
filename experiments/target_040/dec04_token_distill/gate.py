"""Cross-fit teacher reliability on held-out test buyers and replay fixed or adaptive external votes."""

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

from experiments.target_040 import validation
from experiments.target_040.dec04_ensemble.mixer import layout
from experiments.target_040.dec04_readout.ridge import (
    CACHE,
    FLAT,
    digest,
    bootstrap,
    score,
)
from experiments.target_040.fdx_pilot import blend
from .distill import OUT, PROXY, TOK

DEST = OUT / "reliability"
PREVIOUS = Path("experiments/target_040/fdx_transfer/external-20pct")
POLICIES = {
    "none": (0, False),
    "constant10": (10, False),
    "gated10": (10, True),
    "constant20": (20, False),
    "gated20": (20, True),
}


def perfeed(a, n, g):
    off = n.cumsum() - n
    rr = blend.midrank(a, g)
    cen = rr - (n[g] + 1.0) / 2.0
    sd = np.sqrt(np.add.reduceat(cen * cen, off) / n)
    z = cen / np.maximum(sd[g], 1e-8)
    # Candidates sorted in descending score, with deterministic row-order resolution.
    order = np.lexsort((np.arange(len(g)), -a, g))
    rank = np.empty(len(g), "i4")
    rank[order] = np.arange(len(g)) - np.repeat(off, n)
    gap = a[order[off]] - a[order[off + np.minimum(n - 1, 1)]]
    return rr, z, rank, gap


def affinity(a, b, n, off):
    corr = np.add.reduceat(a[1] * b[1], off) / n
    top1 = np.add.reduceat(((a[2] == 0) & (b[2] == 0)).astype("i4"), off)
    top10 = np.add.reduceat(((a[2] < 10) & (b[2] < 10)).astype("i4"), off) / np.minimum(
        n, 10
    )
    return corr, top1, top10


def pack(split):
    f, off, n, g = layout(split)
    h = np.load(OUT / f"heads-{split}.npy")
    old = np.load(PROXY / f"proxy-{split}.npy")
    raw = np.load(CACHE / "fdx-pilot-all" / f"fdx-{split}.npy")
    vals = {
        "fdx": raw,
        "old": old,
        "indep": h[:, :2].mean(1),
        "corr": h[:, 2:].mean(1),
        "e1": h[:, 2],
        "e2": h[:, 3],
        "pure1": h[:, 0],
        "pure2": h[:, 1],
    }
    geom = {k: perfeed(v, n, g) for k, v in vals.items()}
    xx = {
        "log_slate": np.log1p(n),
        "log_history": np.log1p(f["H"].to_numpy()),
        "known_buyer": f["user_id"].to_numpy() > 0,
    }
    for l, r in [
        ("old", "corr"),
        ("indep", "corr"),
        ("corr", "fdx"),
        ("e1", "e2"),
        ("e1", "pure1"),
        ("e2", "pure2"),
        ("fdx", "old"),
    ]:
        for m, v in zip(
            ("rho", "top1", "top10"), affinity(geom[l], geom[r], n, off), strict=True
        ):
            xx[l + "_" + r + "_" + m] = v
    for nm in ["fdx", "old", "corr", "e1", "e2"]:
        gap = geom[nm][3]
        xx[nm + "_gap"] = np.log1p(np.maximum(gap, 0))
    if split == "test":
        actual = np.load(OUT / "donors.npy").mean(1)
        vals = affinity(geom["corr"], perfeed(actual, n, g), n, off)
    else:
        vals = None
    return (
        f,
        n,
        g,
        np.column_stack(list(xx.values())).astype("f8"),
        list(xx),
        vals,
        (geom["e1"][0], geom["e2"][0]),
    )


def learned_gate(train, val):
    tf, _, _, xt, names, response, _ = train
    vf, _, _, xv, *_ = val
    held = np.load(OUT / "test-buyer-partition.npz")["held"]
    uid = tf["user_id"].to_numpy()
    fi = tf["feed_id"].to_numpy()
    hid = np.flatnonzero(held)
    group = np.where(uid > 0, uid, -1 - fi.astype("i8"))
    # Assign random folds to distinct buyers with a reproducible NumPy permutation.
    uni, inv = np.unique(group[held], return_inverse=True)
    tag = np.random.default_rng(20261205).permutation(len(uni)) % 5
    fold = tag[inv]
    y = 0.25 * response[0] + 0.25 * response[1] + 0.5 * response[2]

    def features(x, mean, std):
        z = np.clip((x - mean) / std, -4.5, 4.5)
        return np.column_stack((z, z**2, (z.T * z[:, 0]).T))

    ot = np.empty(len(hid), "f8")
    length_predictions = np.empty(len(hid), "f8")
    st = np.zeros(len(tf), "f8")
    sv = np.zeros(len(vf), "f8")
    weights = {}
    for k in range(5):
        tr = hid[fold != k]
        ho = hid[fold == k]
        assert not np.intersect1d(group[tr], group[ho]).size
        mean = xt[tr].mean(0)
        std = np.maximum(xt[tr].std(0), 0.02)
        model = Ridge(alpha=400.0)
        model.fit(features(xt[tr], mean, std), y[tr])
        ot[fold == k] = model.predict(features(xt[ho], mean, std))
        length_model = Ridge(alpha=400.0)
        length_model.fit(features(xt[tr, :1], mean[:1], std[:1]), y[tr])
        length_predictions[fold == k] = length_model.predict(
            features(xt[ho, :1], mean[:1], std[:1])
        )
        st += model.predict(features(xt, mean, std)) / 5.0
        sv += model.predict(features(xv, mean, std)) / 5.0
        weights[f"mean{k}"] = mean
        weights[f"std{k}"] = std
        weights[f"w{k}"] = model.coef_
        weights[f"b{k}"] = model.intercept_
    st[hid] = ot
    cuts = np.quantile(ot, [0.3, 0.7])
    tiers = lambda x: np.digitize(x, cuts) - 1
    test_tier = tiers(st)
    val_tier = tiers(sv)
    ht = test_tier[held]
    profile = {
        str(q): {
            nm: float(r[held][ht == q].mean())
            for nm, r in zip(
                ("spearman", "top1", "top10", "target"), [*response, y], strict=True
            )
        }
        for q in (-1, 0, 1)
    }
    null = np.mean((y[held] - y[held].mean()) ** 2)
    mse = np.mean((y[held] - ot) ** 2)
    report = dict(
        held_feeds=len(hid),
        oof_buyer_folds=5,
        features=names,
        target="0.25*Spearman + 0.25*top1 + 0.5*overlap@10",
        oof_pred_target_pearson=float(np.corrcoef(ot, y[held])[0, 1]),
        oof_pred_target_spearman=float(spearmanr(ot, y[held]).statistic),
        oof_r2=float(1 - mse / null),
        oof_length_only_r2=float(
            1 - np.mean((y[held] - length_predictions) ** 2) / null
        ),
        cuts=cuts.tolist(),
        tiers=profile,
    )
    np.savez(DEST / "calibrators.npz", **weights)
    for name, pred, tier in [("test", st, test_tier), ("val", sv, val_tier)]:
        np.savez(DEST / f"gate-{name}.npz", confidence=pred, tier=tier)
    return report, test_tier, val_tier


def voted(base, r1, r2, n, g, items, percent):
    r0 = blend.midrank(base, g)
    w = percent[g].astype("i8")
    two = lambda x: np.rint(2 * x).astype("i8")
    combined = (100 - w) * 2 * two(r0) + w * (two(r1) + two(r2))
    order = np.lexsort((items, -r0, -combined, g))
    out = np.empty(len(g), "f4")
    out[order] = n[g] - (np.arange(len(g)) - np.repeat(n.cumsum() - n, n))
    return out


def weights(tier, policy):
    share, dynamic = POLICIES[policy]
    return (
        share + (tier * share // 2 if dynamic else np.zeros(len(tier), "i8"))
    ).astype("i8")


def key_load(path, f, g, items):
    df = pl.read_parquet(path)
    keys = pl.DataFrame({"feed_id": f["feed_id"].to_numpy()[g], "item_id": items})
    assert len(df) == len(keys)
    x = keys.join(
        df, on=validation.KEYS, how="left", validate="1:1", maintain_order="left"
    )["score"].to_numpy()
    assert np.isfinite(x).all()
    return x


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    test = pack("test")
    val = pack("val")
    rel, tt, vt = learned_gate(test, val)
    print("held", rel["oof_r2"], rel["tiers"], flush=True)
    f, n, g, _, _, _, dr = val
    fi = f["feed_id"].to_numpy()
    u = f["user_id"].to_numpy()
    t = f["timestamp"].to_numpy()
    y = np.load(FLAT / "val/cand_target.npy")
    items = np.load(FLAT / "val/cand_item_id.npy")
    early = (t > validation.FIT_END) & (t <= validation.TUNE_END)
    late = t > validation.TUNE_END
    everyone = np.ones(len(n), bool)
    report = {
        "reliability": rel,
        "proxy_metrics": {},
        "shares": {},
        "actual_test": {},
        "external_local_score": None,
    }
    frozen = TOK / "newton"
    for mode in ("temporal", "oof"):
        base = np.load(frozen / f"reference-{mode}-val.npy")
        per = {}
        values = {}
        for policy in POLICIES:
            w = weights(vt, policy)
            values[policy] = (
                voted(base, *dr, n, g, items, w) if policy != "none" else base
            )
            per[policy] = score(n, y, values[policy])
        for policy in POLICIES:
            k = POLICIES[policy][0]
            uniform = "none" if not k else "constant" + str(k)
            waves = {"early": early, "late": late}
            if mode == "oof":
                waves["all"] = everyone
            official, report["organizer_sha256"] = validation.organizer_scorer(
                CACHE / "baseline.zip"
            )
            for wave, m in waves.items():
                rr = m[g]
                df = pl.DataFrame(
                    {"feed_id": fi[g[rr]], "target": y[rr], "score": values[policy][rr]}
                )
                value = official(df)["ndcg"]
                np.testing.assert_allclose(
                    value, per[policy][m].mean(), rtol=0.0, atol=1.0e-10
                )
                dv = (per[policy] - per["none"])[m]
                du = (per[policy] - per[uniform])[m]
                report["proxy_metrics"].setdefault(policy, {})[mode + "-" + wave] = (
                    dict(
                        ndcg=value,
                        delta_vs_base=float(dv.mean()),
                        delta_vs_constant=float(du.mean()),
                        ci95_vs_constant=bootstrap(du, u[m], fi[m], 20261204),
                    )
                )
            if policy in ("gated10", "gated20"):
                np.save(DEST / f"proxy-{policy}-{mode}-val.npy", values[policy])
        if mode == "temporal":
            selected = max(POLICIES, key=lambda k: per[k][early].mean())
            selected_dynamic = max(
                ("gated10", "gated20"), key=lambda k: per[k][early].mean()
            )
            report.update(
                selected_early=selected, selected_dynamic_early=selected_dynamic
            )
            print("locked early policy", selected, selected_dynamic, flush=True)
    tf, tn, tg, _, _, _, tr = test
    ti = np.load(FLAT / "test/cand_item_id.npy")
    true = np.load(OUT / "donors.npy")
    rr = (blend.midrank(true[:, 0], tg), blend.midrank(true[:, 1], tg))
    current = np.load(frozen / "reference-test.npy")
    previous = json.loads((PREVIOUS / "comparison.json").read_text())
    old_path = Path(previous["parents"]["leader"]["file"])
    assert digest(old_path) == previous["parents"]["leader"]["sha256"]
    old = key_load(old_path, tf, tg, ti)
    public_path = PREVIOUS / previous["submission"]
    assert digest(public_path) == previous["submission_sha256"]
    public = key_load(public_path, tf, tg, ti)
    fixed_old = voted(old, *rr, tn, tg, ti, weights(tt, "constant20"))
    np.testing.assert_array_equal(fixed_old, public)
    keys = np.column_stack([tf["feed_id"].to_numpy()[tg], ti])
    gpublic = perfeed(public, tn, tg)

    def comparison(a, b):
        sp, top1, top10 = affinity(a, b, tn, tn.cumsum() - tn)
        return dict(
            top1_equal=int(top1.sum()),
            top1_agreement=float(top1.mean()),
            top10_overlap=float(top10.mean()),
            top10_identical=int((top10 == 1).sum()),
            mean_spearman=float(sp.mean()),
        )

    for policy in ("gated10", "gated20"):
        w = weights(tt, policy)
        vals = weights(vt, policy)
        report["shares"][policy] = dict(
            test_mean=float(w.mean() / 100),
            test_tiers=dict(
                zip(
                    map(str, np.unique(w)),
                    map(int, np.unique(w, return_counts=True)[1]),
                )
            ),
            val_mean=float(vals.mean() / 100),
        )
        surrogate = voted(current, *tr, tn, tg, ti, w)
        np.save(DEST / f"proxy-{policy}-test.npy", surrogate)
        for tag, base in [("original-leader", old), ("current-historical", current)]:
            actual = voted(base, *rr, tn, tg, ti, w)
            ag = perfeed(actual, tn, tg)
            fixed = voted(
                base, *rr, tn, tg, ti, np.full(len(tn), POLICIES[policy][0], "i8")
            )
            rg = perfeed(fixed, tn, tg)
            record = {
                "against_public_80_10_10": comparison(ag, gpublic),
                "against_same_base_constant": comparison(ag, rg),
            }
            # Publish the nominal 20% matched public variant and the early-selected dynamic variant.
            if policy == "gated20" or (
                policy == selected_dynamic and tag == "current-historical"
            ):
                dst = DEST / f"submission-external-{tag}-{policy}.parquet"
                record["file"] = blend.serialize_submission(
                    dst, actual, keys, blend.TEMPLATE
                )
            report["actual_test"][tag + "-" + policy] = record
    report["published_reference"] = {
        "sha256": digest(public_path),
        "source": str(public_path),
        "public_ndcg": json.loads((PREVIOUS / "public-ods.json").read_text())[
            "public_ndcg"
        ],
        "exact_fixed_replay": True,
    }
    (DEST / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print("metrics", report["shares"], report["actual_test"], flush=True)


if __name__ == "__main__":
    main()

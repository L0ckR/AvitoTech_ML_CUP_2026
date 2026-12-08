"""Learn which of a fixed label-free maximal matching of inversions to exchange."""

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from experiments.target_039.learner.fit import FIT_END, TUNE_END

from .....sequential_transducer.context_readout.fit import make_baseline
from .....target_guided_updates.evaluate import assess, components, official_scorer
from ....reweighted.fit import VAL

HERE = Path(__file__).resolve().parent
BANK = Path("/tmp/avito-native-credit")
WORK = BANK / "target-pairs"
THRESHOLDS = [2.0, 0.80, 0.75, 0.70, 0.65, 0.60, 0.575, 0.55, 0.525, 0.50]
ARMS = ("static", "real", "sham")


def match(f, i, b, real):
    st, n = components(f)
    bb = b.astype("f4")
    new = (bb.astype("f8") + 0.5 * real).astype("f4")
    win = []
    aux = []
    ties = 0
    inversions = 0
    disc = 1 / np.log2(np.arange(max(n)) + 2)
    for g, (a, size) in enumerate(zip(st, n)):
        ix = a + np.lexsort((i[a : a + size], -bb[a : a + size]))
        s = bb[ix]
        ss = new[ix]
        tied = np.r_[False, s[1:] == s[:-1]] | np.r_[s[:-1] == s[1:], False]
        ties += int(tied.sum())
        left, right = np.triu_indices(size, 1)
        take = (~tied[left]) & (~tied[right]) & (ss[left] < ss[right])
        left = left[take]
        right = right[take]
        if not len(left):
            continue
        inversions += len(left)
        margin = s[left].astype("f8") - s[right]
        against = ss[right].astype("f8") - ss[left]
        priority = (disc[left] - disc[right]) * np.tanh(np.sqrt(margin * against))
        order = np.lexsort((right, left, -priority))
        used = np.zeros(size, bool)
        for k in order:
            l = left[k]
            r = right[k]
            if used[l] or used[r]:
                continue
            used[l] = used[r] = True
            win.append([g, ix[l], ix[r], l, r])
            aux.append(priority[k])
    pairs = np.asarray(win, "i4")
    assert len(np.unique(pairs[:, 1:3])) == 2 * len(pairs)
    return (
        pairs,
        {
            "total_inversions": inversions,
            "matching": len(pairs),
            "skipped_tied_candidate_rows": ties,
        },
        np.array(aux, "f4"),
    )


def block_features(vals, l, h, oldrank, length):
    aa = vals[l]
    bb = vals[h]
    gap = bb - aa
    return np.column_stack((aa, bb, gap, abs(gap), gap * oldrank, gap * length))


def features(b, delta, pairs, static, cat, st, n):
    g, l, h, pl, ph = pairs.T
    sz = n[g]
    dd = 1 / np.log2(pl + 2) - 1 / np.log2(ph + 2)
    centered = b - np.repeat(np.add.reduceat(b.astype("f8"), st) / n, n)
    d0 = centered[h] - centered[l]
    gap = np.log1p(ph - pl)
    depth = np.log1p(pl)
    length = np.log(sz)
    u = np.column_stack(
        [
            np.ones(len(g)),
            length,
            depth,
            np.log1p(ph),
            gap,
            pl / sz,
            ph / sz,
            (ph - pl) / sz,
            dd,
            d0,
            centered[l],
            centered[h],
            centered[l] * d0,
            centered[h] * d0,
            d0 * depth,
            d0 * gap,
            pl == 0,
            pl <= 4,
            pl <= 9,
            (pl < 5) & (ph >= 5),
            (pl < 10) & (ph >= 10),
            cat[l] == cat[h],
        ]
    )
    keep = [*range(10), 34, 59, 60, 67, 68, 75, 76, 83, 84]
    z1 = static[l][:, keep].astype("f4")
    z2 = static[h][:, keep].astype("f4")
    x = np.column_stack([u, z1, z2, z2 - z1, (z2 - z1) * (pl <= 4)[:, None]])
    # Rank the actual conditional signals inside each slate. Future labels are never consulted.
    q = np.empty_like(delta, "f4")
    for a, size in zip(st, n):
        sl = slice(a, a + size)
        q[sl] = (rankdata(delta[sl], axis=0) - 0.5) / size
    inputs = {"static": x}
    for arm, j in [("real", 0), ("sham", 2)]:
        cols = []
        for signal in [
            delta[:, j],
            delta[:, 1],
            delta[:, j] - delta[:, 1],
            q[:, j],
            q[:, 1],
            q[:, j] - q[:, 1],
        ]:
            cols.append(block_features(signal, l, h, np.log1p(pl), np.log1p(ph - pl)))
        extra = np.column_stack(cols)
        dp = delta[h, j] - delta[l, j]
        dn = delta[h, 1] - delta[l, 1]
        inputs[arm] = np.column_stack(
            [x, extra, dp * dn, d0 * dp, d0 * dn, dp * (pl < 5), dp * (ph < 10)]
        )
    return inputs


def fit_models(inputs, split, target, w):
    mask = split & (target != 0)
    labels = (target[mask] > 0).astype("f8")
    wt = w[mask].astype("f8")
    wt /= wt.sum()
    out = {}
    log = {}
    weights = {}
    for arm, x in inputs.items():
        raw = x[mask].astype("f8")
        mean = wt @ raw
        sd = np.sqrt(wt @ (raw - mean) ** 2).clip(0.02)
        z = ((raw - mean) / sd).clip(-6, 6)
        z[:, 0] = 1
        reg = np.full(z.shape[1], 0.075)
        reg[0] = 0

        def loss(v, z=z, reg=reg):
            s = z @ v
            ll = np.logaddexp(0.0, s) - s * labels
            return float(wt @ ll + 0.5 * (reg * v) @ v), z.T @ (
                wt * (expit(s) - labels)
            ) + reg * v

        res = minimize(
            loss,
            np.zeros(z.shape[1]),
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1e-14, "gtol": 1e-9, "maxiter": 300},
        )
        assert res.success and np.max(abs(res.jac)) < 1e-6
        score = np.empty(len(x), "f8")
        for a in range(0, len(x), 32768):
            xx = ((x[a : a + 32768] - mean) / sd).clip(-6, 6)
            xx[:, 0] = 1
            score[a : a + 32768] = expit(xx @ res.x)
        weights.update({arm + "_mean": mean, arm + "_sd": sd, arm + "_coef": res.x})
        log[arm] = {
            "discordant_pairs": int(mask.sum()),
            "positive": int(labels.sum()),
            "objective": float(res.fun),
            "steps": res.nit,
            "gradient_inf": float(abs(res.jac).max()),
        }
        out[arm] = score
    return out, weights, log


def run():
    WORK.mkdir(exist_ok=True)
    data, b, fit, _ = make_baseline()
    f, i, t, y = (data[k] for k in "fity")
    d = np.load(BANK / "transfer.npz")
    delta = d["full_val_delta"].astype("f8")
    assert d["names"].tolist() == ["real", "ordinary", "sham", "real_minus_ordinary"]
    np.testing.assert_allclose(delta[:, 0] - delta[:, 1], delta[:, 3], atol=3e-6)
    keys = pl.read_parquet(VAL / "val-keys.parquet")
    np.testing.assert_array_equal(keys["feed_id"], f)
    np.testing.assert_array_equal(keys["item_id"], i)
    p, meta, priority = match(f, i, b, delta[:, 0])
    g, hi, lo, upper, lower = p.T
    st, n = components(f)
    disc = 1 / np.log2(np.arange(n.max()) + 2)
    idcg = np.r_[0.0, np.cumsum(disc)][np.add.reduceat(y, st).astype("i4")]
    assert (idcg > 0).all()
    w = (disc[upper] - disc[lower]) / idcg[g]
    target = y[lo].astype("i4") - y[hi].astype("i4")
    gain = target * w
    static = np.load(VAL / "val-X.npy", mmap_mode="r")
    cat = np.load(VAL / "val-cat.npy", mmap_mode="r")
    xx = features(b, delta[:, :3], p, static, cat, st, n)
    probs, weights, training = fit_models(xx, fit[hi], target, w)
    groups = {
        "fit": fit,
        "cal": data["prior"],
        "early": (t > FIT_END) & (t <= TUNE_END),
        "late": t > TUNE_END,
    }
    assert [m[st].sum() for m in groups.values()] == [5006, 2524, 2069, 4811]

    def measure(mask, applied, verify=False):
        ng = int(mask[st].sum())
        in_wave = mask[hi]
        selected = applied & in_wave
        change = np.bincount(g[selected], weights=gain[selected], minlength=len(st))
        dnd = float(change.sum() / ng)

        def counts(v):
            return {
                "selected": int(v.sum()),
                "helped": int(np.sum(target[v] > 0)),
                "hurt": int(np.sum(target[v] < 0)),
                "neutral": int(np.sum(target[v] == 0)),
            }

        report = dict(
            feeds=ng,
            feeds_with_selected=len(np.unique(g[selected])),
            **counts(selected),
            ndcg_delta=dnd,
            feeds_helped=int(np.sum(change > 1e-12)),
            feeds_hurt=int(np.sum(change < -1e-12)),
            top={
                str(k): counts(selected & (upper < k) & (lower >= k))
                for k in (1, 5, 10, 30)
            },
        )
        for k in (1, 5, 10, 30):
            active = selected & (upper < k)
            capped_idcg = np.r_[0.0, np.cumsum(disc)][
                np.minimum(np.add.reduceat(y, st).astype("i4"), k)
            ]
            gain_k = (
                (
                    disc[upper[active]]
                    - np.where(lower[active] < k, disc[lower[active]], 0.0)
                )
                * target[active]
                / capped_idcg[g[active]]
            )
            report["top"][str(k)]["ndcg_at_k_delta"] = float(gain_k.sum() / ng)
        if verify:
            scores = b.copy()
            scores[hi[selected]], scores[lo[selected]] = (
                b[lo[selected]],
                b[hi[selected]],
            )
            newer = assess(scores[mask], f[mask], i[mask], y[mask], official_scorer())
            base = assess(b[mask], f[mask], i[mask], y[mask])
            np.testing.assert_allclose(
                newer["ndcg"] - base["ndcg"], change[mask[st]], atol=1e-13
            )
            report["official_ndcg"] = float(newer["ndcg"].mean())
            report["base_ndcg"] = float(base["ndcg"].mean())
        return report

    curves = {
        a: [
            measure(groups["cal"], s >= threshold)["ndcg_delta"]
            for threshold in THRESHOLDS
        ]
        for a, s in probs.items()
    }
    selected = {a: THRESHOLDS[int(np.argmax(v))] for a, v in curves.items()}
    np.savez(
        WORK / "selector.npz",
        **weights,
        thresholds=[selected[a] for a in ARMS],
        arms=ARMS,
    )
    np.savez(WORK / "validation.npz", pairs=p, priority=priority, **probs)
    info = {
        "pair_construction": meta,
        "training": training,
        "threshold_grid": THRESHOLDS,
        "calibration": curves,
        "selected": selected,
        "waves": {},
    }
    for key, mask in groups.items():
        result = {
            "all": measure(mask, np.ones(len(p), bool), True),
            "oracle": measure(mask, target > 0, True),
        }
        for arm, s in probs.items():
            result[arm] = {
                name: measure(mask, s >= th, True)
                for name, th in [
                    ("own", selected[arm]),
                    ("real_threshold", selected["real"]),
                    ("fixed_half", 0.5),
                ]
            }
        info["waves"][key] = result
    passed = all(
        info["waves"][k]["real"]["own"]["ndcg_delta"]
        > max(
            0.0, *[info["waves"][k][j]["own"]["ndcg_delta"] for j in ["static", "sham"]]
        )
        for k in ("early", "late")
    )
    info["passed_two_waves_and_controls"] = passed
    np.savez(
        HERE / "selector.npz",
        **weights,
        thresholds=[selected[a] for a in ARMS],
        arms=ARMS,
    )
    info["weights_sha256"] = hashlib.sha256(
        (HERE / "selector.npz").read_bytes()
    ).hexdigest()
    info["native_transfer_sha256"] = hashlib.sha256(
        (BANK / "transfer.npz").read_bytes()
    ).hexdigest()
    (HERE / "results.json").write_text(json.dumps(info, indent=2) + "\n")
    print("thresholds", selected, "ready", passed, flush=True)
    for tag, q in info["waves"].items():
        print(
            tag,
            [(k, q[k]["ndcg_delta"]) for k in ("all", "oracle")],
            [(k, q[k]["own"]["ndcg_delta"]) for k in ARMS],
            flush=True,
        )


if __name__ == "__main__":
    run()

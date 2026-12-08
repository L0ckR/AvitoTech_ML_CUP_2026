"""Recalculate raw candidate matching on sampled slates, precision and cutoff DCGs on complete waves."""

import hashlib
import json
import shutil

import numpy as np
from scipy.special import expit

from .run import (
    ARMS,
    BANK,
    FIT_END,
    HERE,
    TUNE_END,
    VAL,
    WORK,
    components,
    features,
    make_baseline,
)


def roc_auc_score(y, score, sample_weight=None):
    weight = np.ones(len(y)) if sample_weight is None else sample_weight
    order = np.argsort(score, kind="stable")
    groups = np.r_[0, np.flatnonzero(np.diff(score[order])) + 1]
    neg = np.add.reduceat(weight[order] * (~y[order]), groups)
    pos = np.add.reduceat(weight[order] * y[order], groups)
    return float(pos @ (neg.cumsum() - 0.5 * neg) / (pos.sum() * neg.sum()))


def direct(sc, f, y, k):
    ix = np.lexsort((y, -sc, f))
    st, sz = components(f)
    r = np.arange(len(f)) - np.repeat(st, sz)
    discount = 1 / np.log2(np.arange(max(sz)) + 2)
    discount[k:] = 0
    ideal = np.r_[0.0, discount.cumsum()][np.add.reduceat(y, st).astype("i4")]
    return np.add.reduceat(y[ix] * discount[r], st) / ideal


def main():
    data, b, old, _ = make_baseline()
    f, i, t, y = (data[k] for k in "fity")
    scores = dict(np.load(WORK / "validation.npz"))
    p = scores["pairs"]
    g, l, h, ll, hh = p.T
    src = np.load(BANK / "transfer.npz")["full_val_delta"].astype("f8")
    s = (b.astype("f8") + 0.5 * src[:, 0]).astype("f4")
    assert np.all((b[l] > b[h]) & (s[l] < s[h])) and len(
        np.unique(p[:, 1:3])
    ) == 2 * len(p)
    res = json.loads((HERE / "results.json").read_text())
    st, n = components(f)
    rng = np.random.default_rng(426371)
    sel = np.sort(rng.choice(len(st), 96, replace=False))
    sample_pair = []
    for row in sel:
        a = st[row]
        size = n[row]
        idx = a + np.lexsort((i[a : a + size], -b[a : a + size]))
        dd = 1 / np.log2(2 + np.arange(size))
        v = b[idx]
        u = s[idx]
        _, rev, cnt = np.unique(v, return_inverse=True, return_counts=True)
        opts = []
        for j in range(size):
            for k in np.flatnonzero((u > u[j]) & (v < v[j]) & (cnt[rev] == 1)):
                if cnt[rev[j]] > 1:
                    continue
                val = (dd[j] - dd[k]) * np.tanh(
                    np.sqrt((float(v[j]) - float(v[k])) * (float(u[k]) - float(u[j])))
                )
                opts.append((-val, j, k))
        taken = set()
        wanted = set()
        for _, j, k in sorted(opts):
            if j in taken or k in taken:
                continue
            taken.update((j, k))
            wanted.add((idx[j], idx[k]))
        chosen = np.flatnonzero(g == row)
        assert set(map(tuple, p[chosen, 1:3])) == wanted
        sample_pair.extend(chosen[:10])
    subset = np.array(sample_pair)
    static = np.load(VAL / "val-X.npy", mmap_mode="r")
    cat = np.load(VAL / "val-cat.npy")
    x = features(b, src[:, :3], p[subset], static, cat, st, n)
    w = np.load(WORK / "selector.npz")
    replay = {}
    for arm in ARMS:
        z = ((x[arm] - w[arm + "_mean"]) / w[arm + "_sd"]).clip(-6, 6)
        z[:, 0] = 1
        expected = expit(z @ w[arm + "_coef"])
        replay[arm] = float(np.max(abs(expected - scores[arm][subset])))
        assert replay[arm] < 1e-12
    target = y[h].astype("i4") - y[l]
    disc = 1 / np.log2(np.arange(max(n)) + 2)
    ny = np.add.reduceat(y, st).astype("i4")
    weight = (disc[ll] - disc[hh]) / np.r_[0.0, disc.cumsum()][ny[g]]
    masks = {
        "fit": old,
        "cal": data["prior"],
        "early": (t > FIT_END) & (t <= TUNE_END),
        "late": t > TUNE_END,
    }
    auc = {}
    err = 0.0
    for name, mask in masks.items():
        incl = mask[l]
        discord = incl & (target != 0)
        auc[name] = {}
        for arm in ARMS:
            pp = scores[arm][discord]
            obs = target[discord] > 0
            auc[name][arm] = {
                "auc": float(roc_auc_score(obs, pp)),
                "discount_weighted_auc": float(
                    roc_auc_score(obs, pp, sample_weight=weight[discord])
                ),
                "accuracy_50": float(np.mean((pp >= 0.5) == obs)),
                "informative_pairs": int(discord.sum()),
            }
        for key, value in res["waves"][name].items():
            if key == "all":
                variants = [(value, incl)]
            elif key == "oracle":
                variants = [(value, incl & (target > 0))]
            else:
                variants = [
                    (value[k], incl & (scores[key] >= th))
                    for k, th in [
                        ("own", res["selected"][key]),
                        ("real_threshold", res["selected"]["real"]),
                        ("fixed_half", 0.5),
                    ]
                ]
            for table, take in variants:
                moved = b.copy()
                moved[l[take]], moved[h[take]] = b[h[take]], b[l[take]]
                for k in [1, 5, 10, 30]:
                    dcap = disc[ll[take]] * (ll[take] < k) - disc[hh[take]] * (
                        hh[take] < k
                    )
                    idcg = np.r_[0.0, disc.cumsum()][np.minimum(ny[g[take]], k)]
                    ndk = float(np.sum(dcap * target[take] / idcg) / mask[st].sum())
                    if key in ("oracle", "real") and (
                        key == "oracle" or table is value["own"]
                    ):
                        ground = (
                            direct(moved[mask], f[mask], y[mask], k)
                            - direct(b[mask], f[mask], y[mask], k)
                        ).mean()
                        err = max(err, abs(ground - ndk))
                        assert abs(ground - ndk) < 1e-12
                    table["top"][str(k)]["ndcg_at_k_delta"] = ndk
    shutil.copyfile(WORK / "selector.npz", HERE / "selector.npz")
    res["weights_sha256"] = hashlib.sha256(
        (HERE / "selector.npz").read_bytes()
    ).hexdigest()
    res["native_transfer_sha256"] = hashlib.sha256(
        (BANK / "transfer.npz").read_bytes()
    ).hexdigest()
    (HERE / "results.json").write_text(json.dumps(res, indent=2) + "\n")
    (HERE / "audit.json").write_text(
        json.dumps(
            {
                "sampled_slates": len(sel),
                "replayed_pair_probabilities": len(subset),
                "maximum_probability_error": replay,
                "maximum_dcg_at_k_error": err,
                "discrimination": auc,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()

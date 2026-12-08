"""Test personalized distributions of item-level historical retrieval channels."""

from collections import defaultdict
import json

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import ndtri

from experiments.neural_fulltrain_20261117.compare import (
    ordinal,
    per_feed_ndcg,
    paired_bootstrap,
)
from experiments.target_039.learner.fit import (
    FIT_END,
    TUNE_END,
    OOF,
    SEEDS,
    score_frame,
)
from experiments.target_039.position_permutation.mid_refit.evaluate import reference
from .attributes import VAL, HERE, WORK, CHANNELS


def lookup(ids, keys, population):
    idx = np.searchsorted(keys, ids).clip(max=len(keys) - 1)
    ok = (ids > 0) & (keys[idx] == ids)
    return population[idx], ok


def affinities(x, profile):
    h, weight = profile
    w = weight / weight.sum()
    diff = x[:, None, :] - h[None, :, :]
    d2 = np.einsum("ijk,ijk->ij", diff, diff)
    mu = np.average(h, weights=w, axis=0)
    sd = np.sqrt(np.average((h - mu) ** 2, weights=w, axis=0) + 0.25)
    return np.column_stack(
        (
            -np.abs(x - mu),
            -np.minimum(np.abs(x - mu) / sd, 6.0),
            -np.log1p(np.min(d2, axis=1)),
            np.log(0.02 + np.exp(-d2 / 2) @ w),
        )
    )


def materialize():
    data = pl.read_parquet(
        sorted(VAL.glob("*.parquet")),
        columns=[
            "feed_id",
            "user_id",
            "timestamp",
            "item_id",
            "category_id",
            "target",
            "history__item_id",
            "history__category_id",
        ],
    ).sort("feed_id")
    table = pl.read_parquet(WORK / "profiles.parquet").sort("item_id")
    keys = table["item_id"].to_numpy()
    n = table["n"].to_numpy()
    attr = table.select(CHANNELS).to_numpy().copy()
    for k in range(attr.shape[1]):
        a = attr[:, k]
        order = np.sort(a)
        pct = (
            np.searchsorted(order, a, "left") + np.searchsorted(order, a, "right")
        ) / (2 * len(order))
        attr[:, k] = ndtri(np.clip(pct, 0.01, 0.99))
    attr *= (n / (n + 2.0))[:, None]
    rows = (
        data.select("feed_id", "item_id", "category_id", "target")
        .explode("item_id", "category_id", "target")
        .sort("feed_id", "item_id")
    )
    sizes = data["item_id"].list.len().to_numpy().astype(np.int64)
    offsets = np.r_[0, np.cumsum(sizes)]
    cid = rows["category_id"].to_numpy()
    x, ok = lookup(rows["item_id"].to_numpy(), keys, attr)
    times = data["timestamp"].to_numpy()
    users = data["user_id"].to_numpy()
    histories = []
    bank = defaultdict(list)
    for i, (h, category) in enumerate(
        data.select("history__item_id", "history__category_id").iter_rows()
    ):
        h = np.array(h[:128], dtype=np.int64)
        cat = np.array(category[:128])
        a, have = lookup(h, keys, attr)
        _, ix = np.unique(h, return_index=True)
        ix = ix[have[ix]]
        profiles = {}
        for c in np.unique(cat[ix]):
            pos = ix[cat[ix] == c]
            if len(pos) < 2:
                continue
            profiles[int(c)] = (a[pos], np.exp2(-pos / 48))
            if times[i] <= FIT_END:
                bank[(int(c), int(np.log2(len(pos))))].append(i)
        histories.append(profiles)
    rng = np.random.default_rng(260123)
    spec = {
        key: np.array(sorted(vals, key=lambda i: times[i]))
        for key, vals in bank.items()
    }
    matrix = np.zeros((len(rows), 8), np.float32)
    placebo = np.zeros_like(matrix)
    supported = np.zeros(len(rows), bool)
    for i, profiles in enumerate(histories):
        start, end = offsets[i : i + 2]
        cc = cid[start:end]
        for c, profile in profiles.items():
            rr = np.flatnonzero((cc == c) & ok[start:end]) + start
            if not len(rr):
                continue
            candidates = spec.get((c, int(np.log2(len(profile[1])))))
            if candidates is None:
                continue
            prior = np.searchsorted(times[candidates], times[i], side="left")
            if prior < 2:
                continue
            donor = candidates[rng.integers(prior)]
            if users[donor] == users[i] and users[i] > 0:
                continue
            real = affinities(x[rr], profile)
            fake = affinities(x[rr], histories[donor][c])
            matrix[rr] = real - fake
            placebo[rr] = (real - fake) * (-1 if rng.random() < 0.5 else 1)
            supported[rr] = True
    print("features ready", len(rows), supported.sum(), flush=True)
    return data, rows, sizes, matrix, placebo, supported


def fit(x, starts, n, anchor, y):
    w = y / np.repeat(np.add.reduceat(y, starts), n)

    def objective(b):
        score = anchor + x @ b
        score = score - np.repeat(np.maximum.reduceat(score, starts), n)
        e = np.exp(score)
        z = np.add.reduceat(e, starts)
        prob = e / np.repeat(z, n)
        loss = (np.log(z).sum() - w @ score) / len(n) + 0.5 * 0.02 * (b @ b)
        grad = x.T @ (prob - w) / len(n) + 0.02 * b
        return loss, grad

    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise ValueError(result.message)
    return result.x


def main():
    data, rows, sizes, x, placebo, supported = materialize()
    ids = data["feed_id"].to_numpy()
    times = data["timestamp"].to_numpy()
    users = data["user_id"].to_numpy()
    rf, ri, y = (rows[c].to_numpy() for c in ("feed_id", "item_id", "target"))
    original, meta, _, incumbent, *_ = reference()
    warm = times <= FIT_END
    held = ~warm
    warm_rows = np.repeat(warm, sizes)
    held_rows = ~warm_rows
    head = rows.filter(warm_rows)
    tail = rows.filter(held_rows)
    assert original.select(
        pl.col("feed_id", "item_id").cast(pl.Int32), "target"
    ).equals(tail.select("feed_id", "item_id", "target"))
    orig_seed = [
        ordinal(
            rf[warm_rows],
            ri[warm_rows],
            score_frame(OOF / f"oof_nn_seed-{seed}.parquet", head).to_numpy(),
        )
        for seed in SEEDS
    ]
    rank = np.zeros(len(rows))
    rank[warm_rows] = ordinal(rf[warm_rows], ri[warm_rows], np.mean(orig_seed, axis=0))
    rank[held_rows] = incumbent
    pct = (rank - 0.5) / np.repeat(sizes, sizes)
    anchor = 0.6 * np.log(pct / (1 - pct))
    learn = warm & ((users <= 0) | ~np.isin(users, users[held]))
    learn_rows = np.repeat(learn, sizes)
    n = sizes[learn]
    starts = np.r_[0, np.cumsum(n)[:-1]].astype(np.int64)
    arms = {"incumbent": rank}
    coef = {}
    for name, m in (("profile", x), ("sham", placebo)):
        b = fit(
            m[learn_rows].astype(np.float64),
            starts,
            n,
            anchor[learn_rows],
            y[learn_rows],
        )
        coef[name] = b.tolist()
        arms[name] = ordinal(rf, ri, anchor + m @ b)
    report = {
        "features": "Within-category matched own-versus-donor preference in past-production f1/f2/f3 item profiles, using the first 128 history events with repeated items removed and recent events weighted more highly. Same-stratum earlier donors, frozen OOF fit; conditional logistic residual L2=0.02.",
        "source_shards": 128,
        "fit_feeds": int(learn.sum()),
        "coefs": coef,
        "waves": {},
    }
    for label, mask in (
        ("early", held & (times <= TUNE_END)),
        ("late", times > TUNE_END),
    ):
        m = np.repeat(mask, sizes)
        v = {key: per_feed_ndcg(rf[m], y[m], a[m])[1] for key, a in arms.items()}
        clusters = np.where(users[mask] > 0, users[mask], -1 - ids[mask])
        stats = {
            f"{one}-{two}": paired_bootstrap(v[one] - v[two], clusters)
            for one, two in (
                ("profile", "incumbent"),
                ("profile", "sham"),
                ("sham", "incumbent"),
            )
        }
        report["waves"][label] = {
            "n": int(mask.sum()),
            "candidate_coverage": float(supported[m].mean()),
            "positive_coverage": float(supported[m & (y > 0)].mean()),
            "ndcg": {k: float(z.mean()) for k, z in v.items()},
            "paired": stats,
            "changed_first": int(
                np.sum(
                    (arms["profile"][m] == np.repeat(sizes[mask], sizes[mask]))
                    & (arms["profile"][m] != rank[m])
                )
            ),
        }
    (HERE / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(report["waves"], flush=True)


if __name__ == "__main__":
    main()

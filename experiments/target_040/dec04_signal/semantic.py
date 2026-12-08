"""Estimate next-interest lift conditional on earlier item clusters with position-adjusted exposures."""

import hashlib
import json

import numpy as np
import polars as pl
from sklearn.cluster import MiniBatchKMeans
from .competition import FLAT, RAW, OUT, load, normalized

K = 24
GROUPS = 54 * (K + 1)
CHANNELS = ("newest", "recent_mode", "past_mode", "strong", "user_state")
COHORT = 20261204


def selected_rows():
    feeds = pl.read_parquet(FLAT / "train/feeds.parquet")
    N = len(feeds)
    gen = np.random.default_rng(20261202)
    bounds = np.linspace(0, N, 65, dtype=np.int64)
    sizes = np.diff(np.linspace(0, 630242, 65, dtype=np.int64))
    starts = [
        gen.integers(lo, hi - n + 1)
        for lo, hi, n in zip(bounds[:-1], bounds[1:], sizes)
    ]
    eligible = np.concatenate(
        [np.arange(start, start + n) for start, n in zip(starts, sizes)]
    )[:630241]
    banned = np.unique(
        np.concatenate(
            [
                pl.read_parquet(FLAT / s / "feeds.parquet", columns=["user_id"])[
                    "user_id"
                ].to_numpy()
                for s in ("val", "test")
            ]
        )
    )
    keep = eligible[~np.isin(feeds["user_id"].to_numpy()[eligible], banned[banned > 0])]
    chosen = np.sort(np.random.default_rng(COHORT).choice(keep, 131072, replace=False))
    return feeds, chosen


def rows(starts, sizes):
    offsets = sizes.cumsum() - sizes
    return np.repeat(starts - offsets, sizes) + np.arange(sizes.sum())


def bank(split):
    d = RAW / split / "item_embeddings"
    return np.memmap(
        d / "data.memmap",
        mode="r",
        dtype="i1",
        shape=tuple(json.loads((d / "data.meta").read_text())["shape"]),
    )


def fit_codebook(feeds, ids):
    gen = np.random.default_rng(COHORT)
    idx = load("train", "cand_emb_idx")
    cat = load("train", "cand_category_id")
    emb = bank("train")
    feed = feeds[ids]
    co = feed["cand_off"].to_numpy()
    sizes = feed["M"].to_numpy()
    sampled = np.concatenate([co + gen.integers(sizes) for i in range(3)])
    sampled = sampled[idx[sampled] >= 0]
    categories = cat[sampled]
    e = normalized(emb[idx[sampled]])
    book = np.zeros((54, K, 128), "f4")
    for c in np.unique(categories):
        vectors = e[categories == c]
        if len(vectors) < K:
            continue
        km = MiniBatchKMeans(
            n_clusters=K, n_init=1, max_iter=20, random_state=COHORT, batch_size=1024
        )
        book[c] = km.fit(vectors).cluster_centers_
    np.save(OUT / "semantic-centroids.npy", book)
    user_vectors = normalized(load("train", "user_emb")[ids])
    km = MiniBatchKMeans(
        n_clusters=128, n_init=1, max_iter=20, random_state=COHORT, batch_size=1024
    )
    users = km.fit(user_vectors).cluster_centers_
    np.save(OUT / "semantic-user-centroids.npy", users)
    return book, users


def codes(emb, ci, cc, book):
    result = cc.astype("i2") * (K + 1) + K
    order = np.argsort(cc, kind="stable")
    csort = cc[order]
    starts = np.r_[0, np.flatnonzero(csort[1:] != csort[:-1]) + 1, len(order)]
    for i, j in zip(starts[:-1], starts[1:]):
        take = order[i:j]
        good = take[ci[take] >= 0]
        k = csort[i]
        cent = book[k]
        if not len(good) or not np.any(cent):
            continue
        result[good] = k.astype("i2") * (K + 1) + np.argmax(
            normalized(emb[ci[good]]) @ cent.T - 0.5 * np.square(cent).sum(1), axis=1
        ).astype("i2")
    return result


def build_codes(split, frame, ids, book, users):
    print("encoding", split, len(ids), flush=True)
    emb = bank(split)
    cf, hf, ci, hi, t, u = [
        load(split, k)
        for k in (
            "cand_category_id",
            "hist_category_id",
            "cand_emb_idx",
            "hist_emb_idx",
            "hist_event_type",
            "user_emb",
        )
    ]
    n = frame["M"].to_numpy()[ids]
    h = frame["H"].to_numpy()[ids]
    co = frame["cand_off"].to_numpy()[ids]
    ho = frame["hist_off"].to_numpy()[ids]
    z = n.cumsum() - n
    candidate = np.zeros(n.sum(), "i2")
    context = np.zeros((len(ids), len(CHANNELS)), "i2")
    context[:, 0:4] = GROUPS
    uv = normalized(u[ids])
    context[:, 4] = (uv @ users.T - 0.5 * np.square(users).sum(1)).argmax(1)
    for l in range(0, len(ids), 1024):
        sl = slice(l, l + 1024)
        rr = rows(co[sl], n[sl])
        rh = rows(ho[sl], h[sl])
        a = int(z[l])
        candidate[a : a + len(rr)] = codes(emb, ci[rr], cf[rr], book)
        if not len(rh):
            continue
        hs = codes(emb, hi[rh], hf[rh], book)
        et = t[rh]
        start = 0
        for j, hh in enumerate(h[sl]):
            v = hs[start : start + hh]
            typ = et[start : start + hh]
            start += hh
            if not len(v):
                continue
            context[l + j, 0] = v[0]
            for col, arr in ((1, v[:12]), (2, v[12:80])):
                if len(arr):
                    # Favor the latest group among all tied modes.
                    cts = np.bincount(arr, minlength=GROUPS)
                    context[l + j, col] = arr[np.argmax(cts[arr])]
            strong = v[typ != 1]
            if len(strong):
                context[l + j, 3] = strong[0]
    return candidate, context, n, co


def score_basis(code, ctx, n, banks):
    matrix = np.empty((len(code), len(CHANNELS) + 2), "f4")
    prior, loglifts = banks
    matrix[:, 0] = prior[code]
    for j in range(len(CHANNELS)):
        q = np.repeat(ctx[:, j], n)
        matrix[:, 1 + j] = loglifts[j][q, code]
    # Sparse interests across different history depths get one max-pool view.
    matrix[:, -1] = matrix[:, 1:5].max(1)
    return matrix


def learn(code, ctx, n, co):
    inds = rows(co, n)
    y = load("train", "cand_target")[inds].astype("f4")
    pos = load("train", "cand_pos")[inds]
    size_bin = np.digitize(n, [15, 35, 65, 125, 225])
    pbin = np.minimum(55, (np.log2(1 + np.maximum(0, pos)) * 6).astype(int))
    joint = np.repeat(size_bin, n) * 56 + pbin
    hits = np.bincount(joint, weights=y, minlength=336)
    cnt = np.bincount(joint, minlength=336)
    p = (hits + 10 * (y.sum() / len(y))) / (cnt + 10)
    start = n.cumsum() - n
    expected = p[joint]
    click_count = np.add.reduceat(y, start)
    expected *= np.repeat((click_count + 0.25) / np.add.reduceat(expected, start), n)
    # Same total mass per slate for numerator and denominator, plus smooth cold code priors.
    y += 0.25 * np.repeat(1 / n, n)
    marg = np.bincount(code, weights=y, minlength=GROUPS)
    denom = np.bincount(code, weights=expected, minlength=GROUPS)
    parent_pos = marg.reshape(54, K + 1).sum(1)
    parent_exp = denom.reshape(54, K + 1).sum(1)
    base = (parent_pos + 15) / (parent_exp + 15)
    prior = (marg + 40 * np.repeat(base, K + 1)) / (denom + 40)
    tables = []
    for j in range(len(CHANNELS)):
        a = np.repeat(ctx[:, j].astype("i4"), n) * GROUPS + code
        shape = (GROUPS + 1, GROUPS)
        nc = np.prod(shape)
        num = np.bincount(a, weights=y, minlength=nc).reshape(shape)
        den = np.bincount(a, weights=expected, minlength=nc).reshape(shape)
        # Two levels of empirical-Bayes backoff, to the candidate category within context, then the global item cluster.
        global_prior = prior[None, :]
        category_num = num.reshape(shape[0], 54, K + 1).sum(2)
        category_den = (den * global_prior).reshape(shape[0], 54, K + 1).sum(2)
        cat_lift = (category_num + 30) / (category_den + 30)
        smooth = np.repeat(cat_lift, K + 1, axis=1) * global_prior
        ratio = (num + 15 * smooth) / (den + 15)
        tables.append(np.log(np.maximum(ratio / global_prior, 1.0e-6)).astype("f4"))
    return np.log(prior).astype("f4"), tables


def main():
    frame, ids = selected_rows()
    selected = frame[ids]
    n = selected["M"].to_numpy()
    h = selected["H"].to_numpy()
    receipt = {
        "train_feeds": len(ids),
        "train_rows": int(n.sum()),
        "prior_history_events": int(h.sum()),
        "train_fidx_sha256": hashlib.sha256(ids.astype("<i8")).hexdigest(),
        "cohort_seed": COHORT,
        "roster": "uniform 131072 from 630242 reference intervals truncated to 630241 and excluding known val/test buyers",
        "labels": "train-only, position- and slate-adjusted expected clicks",
        "latent_clusters_per_category": K,
        "feature_columns": ["cluster_prior", *CHANNELS, "history_max"],
    }
    np.save(OUT / "semantic-train-ids.npy", ids)
    (OUT / "semantic-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(receipt, flush=True)
    book, users = fit_codebook(frame, ids)
    data = build_codes("train", frame, ids, book, users)
    b = learn(*data)
    del data
    np.savez(OUT / "semantic-lift.npz", prior=b[0], tables=b[1])
    for s in ("val", "test"):
        frame = pl.read_parquet(FLAT / s / "feeds.parquet")
        ids = np.arange(len(frame))
        code, ctx, counts, _ = build_codes(s, frame, ids, book, users)
        z = score_basis(code, ctx, counts, b)
        assert np.isfinite(z).all()
        np.save(OUT / (s + "-semantic.npy"), z)
        print(s, z.shape, flush=True)


if __name__ == "__main__":
    main()

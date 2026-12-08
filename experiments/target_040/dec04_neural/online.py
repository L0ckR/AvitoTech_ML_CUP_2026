"""Use only completed, earlier two-hour bins of other buyers to form target-domain content priors."""

import json

import numpy as np
from sklearn.cluster import KMeans
from avito_ranker.data.flatten import read_feeds, read_flat

from ..dec04_signal.semantic import K, bank, codes
from ..dec04_signal.competition import normalized
from ..fdx_pilot.train import training_indices, write_array
from .train import OUT


NCAT = 54
FOLDS = 4
KINDS = (
    4  # candidate exposure, recent views in feed, views from any source, other types
)
SEGMENTS = 8
FOLDER = OUT.parent / "online"


def representations(split, name, selected, book, projections):
    cat = read_flat(split, name + "_category_id")[selected]
    emb = read_flat(split, name + "_emb_idx")[selected]
    vectors = bank(split)
    centers = book.mean(1)
    binary = np.left_shift(1, np.arange(6)).astype("i2")
    keys = np.empty((len(cat), 4), dtype="i2")
    for l in range(0, len(cat), 65536):
        sl = slice(l, l + 65536)
        c, e = cat[sl], emb[sl]
        keys[sl, 0] = codes(vectors, e, c, book) % (K + 1)
        x = normalized(vectors[np.maximum(e, 0)]) - centers[c]
        # Multiple directional hashes supply independent within-category content neighborhoods.
        signs = (x @ projections > 0).reshape(len(x), 3, 6).astype("i2")
        keys[sl, 1:] = np.where(e[:, None] >= 0, signs @ binary, 64)
    return cat, keys


def ratio(hist, exp, parent_hist, parent_exp, width, prior):
    bg = (exp + 1) / (parent_exp + width)
    return np.log((hist + prior * bg) / (parent_hist + prior) / bg).clip(-5, 5)


def build(split, book, user_book):
    frame = read_feeds(split)
    ts = frame["timestamp"].to_numpy().astype("i8")
    uid = frame["user_id"].to_numpy()
    feed = frame["feed_id"].to_numpy()
    bucket = (ts - ts.min()) // 7200
    owners = np.where(uid > 0, uid, -1 - np.arange(len(uid)))
    fold = owners % FOLDS
    # Each buyer contributes at most one snapshot. At the close of its bucket, this
    # first-appearance rule can be applied without inspecting a later bucket.
    order = np.lexsort((feed, ts))
    _, first = np.unique(owners[order], return_index=True)
    contributes = np.zeros(len(uid), bool)
    contributes[order[first]] = True
    u = normalized(read_flat(split, "user_emb"))
    segment = (u @ user_book.T - 0.5 * (user_book**2).sum(1)).argmax(1)
    cf = read_flat(split, "cand_fidx").astype("i8")
    hf0 = read_flat(split, "hist_fidx")
    keep = np.flatnonzero((read_flat(split, "hist_hpos") < 96) & contributes[hf0])
    hf = hf0[keep].astype("i8")
    slot = read_flat(split, "hist_hpos")[keep]
    kind, src = [
        read_flat(split, "hist_" + f)[keep] for f in ("event_type", "event_source")
    ]
    hid = read_flat(split, "hist_item_id")[keep]
    cid = read_flat(split, "cand_item_id")
    # Unique IDs only allocate literal key slots; statistics are inserted in chronological order below.
    all_ids = np.union1d(hid, cid)
    hi, ci = np.searchsorted(all_ids, hid), np.searchsorted(all_ids, cid)
    rng = np.random.default_rng(1284)
    proj = rng.normal(size=(128, 18)).astype("f4")
    hc, hk = representations(split, "hist", keep, book, proj)
    cc, ck = representations(split, "cand", slice(None), book, proj)
    hweights = np.column_stack(
        [
            ((kind == 1) & (src == 1)) * np.exp(-slot.astype("f4") / 12),
            (kind == 1) / (1 + slot.astype("f4") / 32),
            (kind != 1) / (1 + slot.astype("f4") / 32),
        ]
    ).astype("f4")
    widths = [
        NCAT,
        NCAT * (K + 1),
        SEGMENTS * NCAT,
        SEGMENTS * NCAT * (K + 1),
        *[NCAT * 65] * 3,
    ]
    stats = [np.zeros((FOLDS + 1, w, KINDS), "f4") for w in [*widths, len(all_ids)]]

    def keys(cat, content, users, items):
        c = cat.astype("i4")
        segcat = users * NCAT + c
        return [
            c,
            c * (K + 1) + content[:, 0],
            segcat,
            segcat * (K + 1) + content[:, 0],
            *(c * 65 + content[:, j] for j in (1, 2, 3)),
            items,
        ]

    def lookup(st, key, held):
        return st[FOLDS, key] - st[held, key]

    def insert(features, idx, fold_ids, weights):
        # Row FOLDS holds all earlier buyers. Removing the query buyer's complete
        # partition excludes both that buyer and unrelated hash collisions.
        for st, feature in zip(stats, features, strict=True):
            use = feature[idx]
            for col in np.flatnonzero(weights.any(0)):
                np.add.at(st[:, :, col], (fold_ids, use), weights[:, col])
                np.add.at(st[FOLDS, :, col], use, weights[:, col])

    ca = keys(cc, ck, segment[cf], ci)
    ha = keys(hc, hk, segment[hf], hi)
    result = np.zeros((len(cf), 16), "f4")
    cb, hb = bucket[cf], bucket[hf]
    for t in range(int(bucket.max()) + 1):
        rows = np.flatnonzero(cb == t)
        if t and len(rows):
            held = fold[cf[rows]]
            vals = [
                lookup(state, col[rows], held)
                for state, col in zip(stats, ca, strict=True)
            ]
            cat, sem, segcat, segsem, *tail = vals
            totals = stats[0].sum(1)
            global_total = totals[FOLDS] - totals[held]
            exact = tail[-1]
            for j in range(1, KINDS):
                col = (j - 1) * 4
                result[rows, col] = ratio(
                    cat[:, j],
                    cat[:, 0],
                    global_total[:, j],
                    global_total[:, 0],
                    NCAT,
                    100,
                )
                result[rows, col + 1] = ratio(
                    sem[:, j], sem[:, 0], cat[:, j], cat[:, 0], K + 1, 36
                )
                result[rows, col + 2] = ratio(
                    segsem[:, j], segsem[:, 0], segcat[:, j], segcat[:, 0], K + 1, 60
                )
                result[rows, col + 3] = np.mean(
                    [
                        ratio(h[:, j], h[:, 0], cat[:, j], cat[:, 0], 65, 50)
                        for h in tail[:-1]
                    ],
                    axis=0,
                )
            result[rows, 12:] = np.log1p(np.maximum(exact, 0))
        donors = rows[contributes[cf[rows]]]
        w = np.zeros((len(donors), KINDS), "f4")
        w[:, 0] = 1
        insert(ca, donors, fold[cf[donors]], w)
        prior = np.flatnonzero(hb == t)
        w = np.zeros((len(prior), KINDS), "f4")
        w[:, 1:] = hweights[prior]
        insert(ha, prior, fold[hf[prior]], w)
        if t % 12 == 0:
            print(split, "closed bin", t, flush=True)
    assert np.isfinite(result).all() and (result[cb == 0] == 0).all()
    write_array(FOLDER / f"{split}-online.npy", result)
    return {
        "feeds": len(uid),
        "unique_buyers_or_anonymous_feeds": int(contributes.sum()),
        "bins": int(bucket.max()) + 1,
        "cutoff_seconds": 7200,
        "rows": len(result),
    }


def main():
    FOLDER.mkdir(exist_ok=True)
    signals = OUT.parent.parent / "dec04_signal"
    ids = np.load(signals / "semantic-train-ids.npy")
    panel = training_indices(3151208, 630242, 20261202)[:630241]
    assert len(ids) == 131072 and np.isin(ids, panel).all()
    book = np.load(signals / "semantic-centroids.npy")
    user_book = (
        KMeans(SEGMENTS, n_init=3, random_state=1284)
        .fit(np.load(signals / "semantic-user-centroids.npy"))
        .cluster_centers_
    )
    proof = {s: build(s, book, user_book) for s in ("val", "test")}
    proof.update(
        buyer_exclusion="Four stable partitions per split; query partition entirely excluded",
        codebook_train_feeds=len(ids),
        unseen_bins="zero prior",
        target_labels_read=False,
    )
    (FOLDER / "receipt.json").write_text(json.dumps(proof, indent=2))


if __name__ == "__main__":
    main()

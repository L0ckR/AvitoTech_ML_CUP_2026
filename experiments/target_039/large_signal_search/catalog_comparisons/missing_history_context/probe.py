"""Does the imputed vector preserve a hidden listing's choice of two same-category offerings?"""

import numpy as np
from .fit import unit
from .stage import HERE, WORK, VAL, save, official
from ...market.graph import embeddings
from ...choice_expert.evaluate import FIT_END, TUNE_END


def buckets(n):
    return np.where(n <= 3, n, np.where(n <= 7, 4, np.where(n <= 15, 8, 16)))


def sample():
    root = WORK / "val"
    ids = np.load(root / "masked-items.npy")
    category = np.load(root / "masked-cat.npy")
    terms = np.load(root / "hist-items.npy")
    known = np.load(root / "hist-idx.npy")
    index = known[np.searchsorted(terms, ids)]
    assert (index >= 0).all()
    native = embeddings(VAL.parent)
    truth = unit(native[index])
    donors = np.load(WORK / "records.npy", mmap_mode="r")
    tt = np.load(WORK / "targets.npy")
    target_row = np.searchsorted(tt, ids)
    offset = np.r_[0, np.bincount(donors[:, 0], minlength=len(tt)).cumsum()]
    reverse = np.load("/tmp/avito-identity-resolution/train-row-id.npy", mmap_mode="r")
    val = official(VAL).select(
        "feed_id",
        "timestamp",
        "user_id",
        "item_id",
        "item_id__embedding_idx",
        "category_id",
        "history__item_id",
    )
    rng = np.random.default_rng(830487)
    used = np.zeros(len(ids), bool)
    rows = []
    offers = []
    for f in rng.permutation(len(val)):
        feed, time, buyer, c, idx, cat, h = val.row(int(f))
        c = np.asarray(c)
        idx = np.asarray(idx)
        cat = np.asarray(cat)
        h = np.unique(h)
        ix = np.searchsorted(ids, h)
        good = (ix < len(ids)) & (ids[ix.clip(max=len(ids) - 1)] == h)
        possible = ix[good]
        possible = possible[~used[possible]]
        if not len(possible):
            continue
        table = unit(native[idx.clip(min=0)])
        groups = {}
        for k in np.unique(category[possible]):
            groups[k] = np.flatnonzero((cat == k) & (idx >= 0))
        for j in possible:
            pool = groups[category[j]]
            pool = pool[c[pool] != ids[j]]
            if len(pool) < 2:
                continue
            original = len(pool)
            source = donors[offset[target_row[j]] : offset[target_row[j] + 1]]
            source_neighbor_ids = reverse[source[:, 8:12][np.arange(4)[None, :] < source[:, 7, None]]]
            pool = pool[~np.isin(c[pool], source_neighbor_ids)]
            if len(pool) < 2:
                continue
            used[j] = True
            relevance = table[pool] @ truth[j]
            take = rng.choice(len(pool), 2, replace=False)
            u0, v0 = pool[take]
            best = pool[np.argsort(-relevance, kind="stable")[: max(2, min(8, len(pool)))]]
            u1, v1 = rng.choice(best, 2, replace=False)
            rows.append([j, feed, time, buyer, len(pool), original])
            offers.append([idx[u0], idx[v0], idx[u1], idx[v1]])
    rows = np.asarray(rows, "i4")
    offers = np.asarray(offers, "i4")
    np.savez(WORK / "probe.npz", rows=rows, offers=offers)
    return rows, offers, truth, native


def main():
    r, offers, truth, native = sample()
    raw = WORK / "val"
    real = unit(np.load(raw / "masked-real.npy"))
    sham = unit(np.load(raw / "masked-sham.npy"))
    center = unit(np.load(raw / "masked-center.npy"))
    moved = np.load(raw / "masked-items.npy") != np.load(raw / "masked-sham_item.npy")
    n = np.load(raw / "masked-n_donors.npy")
    cat = np.load(raw / "masked-cat.npy")
    j, feed, t, uid = r.T[:4]
    assert len(j) == len(np.unique(j))
    gt = cat[j].astype("i4") * 32 + buckets(n[j])
    genuine = np.load(raw / "genuine.npy")
    gseen = np.load(raw / "items.npy")
    cg = np.load(raw / "cat.npy").astype("i4") * 32 + buckets(np.load(raw / "n_donors.npy"))
    occ = np.load(raw / "genuine_occurrences.npy")[np.searchsorted(genuine, gseen)]
    n_true = np.bincount(cg, weights=occ, minlength=4096)
    result = {}
    strict_directions = {}
    for typ, start in [("uniform_within_category", 0), ("two_of_closest_eight", 2)]:
        delta = unit(native[offers[:, start]]) - unit(native[offers[:, start + 1]])
        gold = np.sum(truth[j] * delta, axis=1)
        result[typ] = {}
        scores = {
            name: np.sum(x[j] * delta, axis=1)
            for name, x in [("real", real), ("matched_sham", sham), ("category_center", center)]
        }
        good = {
            name: (np.sign(s) == np.sign(gold)).astype(float) + 0.5 * (s == 0) for name, s in scores.items()
        }
        for wave, mask in [
            ("overall", np.ones(len(j), bool)),
            ("old", t <= FIT_END),
            ("early", (t > FIT_END) & (t <= TUNE_END)),
            ("late", t > TUNE_END),
        ]:
            mask = mask & (gold != 0) & moved[j]
            e = gt[mask]
            number = np.bincount(e, minlength=4096)
            mass = np.divide(n_true, number, out=np.zeros_like(n_true), where=number > 0)[e]
            alt = good["real"][mask] - good["matched_sham"][mask]
            w = mass / mass.sum()
            stats = dict(
                distinct_masked_ids=int(mask.sum()),
                different_query_buyers=int(len(np.unique(uid[mask][uid[mask] > 0]))),
                distinct_query_feeds=int(len(np.unique(feed[mask]))),
                both_candidate_ids_absent_from_used_source_neighbors=True,
                agreement={k: float(v[mask].mean()) for k, v in good.items()},
                weighted_for_actual_gaps={k: float(v[mask] @ w) for k, v in good.items()},
                actual_gap_mass_in_common_category_degree_cells=float(
                    n_true[number > 0].sum() / n_true.sum()
                ),
                wins_against_sham=int((alt > 0).sum()),
                losses_to_sham=int((alt < 0).sum()),
                median_absolute_true_margin=float(np.median(np.abs(gold[mask]))),
            )
            result[typ][wave] = stats
        strict_directions[typ] = np.asarray(delta, "f4")
    # Independent matched-null rotations for the predeclared simple pair.
    groups = cat.astype("i8") * 128 + np.where(n <= 12, n, 13 + np.floor(np.log2(n)).astype("i4"))
    bins = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rgen = np.random.default_rng(776440)
    means = []
    delta = strict_directions["uniform_within_category"]
    gold = np.sum(truth[j] * delta, axis=1)
    mask = (gold != 0) & moved[j]
    for _ in range(32):
        assignment = np.arange(len(n))
        for subset in bins:
            q = rgen.permutation(subset)
            assignment[q] = np.roll(q, len(q) // 2)
        sc = np.sum(real[assignment[j]] * delta, axis=1)
        means.append(
            float(((np.sign(sc[mask]) == np.sign(gold[mask])).astype(float) + 0.5 * (sc[mask] == 0)).mean())
        )
    save(
        HERE / "probe.json",
        dict(
            real_pairs=len(j),
            removed_donor_neighbor_candidates=int((r[:, 5] - r[:, 4]).sum()),
            controls={
                k: float(v) for k, v in zip(["minimum", "median", "maximum"], np.quantile(means, [0, 0.5, 1]))
            },
            probes=result,
        ),
    )
    print(
        "PROBE",
        [
            (w, r0["agreement"], r0["weighted_for_actual_gaps"])
            for w, r0 in result["uniform_within_category"].items()
        ],
        flush=True,
    )


if __name__ == "__main__":
    main()

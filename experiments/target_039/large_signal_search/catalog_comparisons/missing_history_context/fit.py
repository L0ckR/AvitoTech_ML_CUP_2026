"""Infer distinct-buyer context directions and map them into the official split's vector coordinates."""

import numpy as np
from .stage import HERE, WORK, VAL, TEST, save, inverse
from ...market.graph import embeddings, RAW_TRAIN


def unit(x):
    x = np.asarray(x, dtype="f4")
    return x / np.maximum(1e-8, np.linalg.norm(x, axis=-1, keepdims=True))


def sum_vectors(table, records, cat, nt, write_records=True):
    # One vote per independent user and item. Keep their most recent usable snapshot.
    valid = records[:, 4] == cat[records[:, 0]]
    z = records[valid]
    ix = np.lexsort((z[:, 3], -z[:, 2], z[:, 1], z[:, 0]))
    z = z[ix]
    first = np.r_[True, (z[1:, 0] != z[:-1, 0]) | (z[1:, 1] != z[:-1, 1])]
    z = np.ascontiguousarray(z[first])
    del records
    count = np.bincount(z[:, 0], minlength=nt).astype("i4")
    total = np.zeros((nt, 128), "f4")
    neighbors = z[:, 8:12]
    ids = np.unique(neighbors[np.arange(4)[None, :] < z[:, 7, None]])
    lut = np.full(len(table), -1, "i4")
    lut[ids] = np.arange(len(ids), dtype="i4")
    compact = np.empty((len(ids), 128), "i1")
    for a in range(0, len(ids), 262144):
        compact[a : a + 262144] = table[ids[a : a + 262144]]
    for a in range(0, len(z), 8192):
        b = z[a : a + 8192]
        contexts = np.zeros((len(b), 128), "f4")
        w = 1 / (1 + b[:, 12:].astype("f4"))
        for j in range(4):
            mask = b[:, 7] > j
            contexts[mask] += unit(compact[lut[b[mask, 8 + j]]]) * w[mask, j, None]
        # Each buyer has the same norm regardless of context length or repeated snapshots.
        z_norm = unit(contexts)
        offset = np.r_[0, np.flatnonzero(np.diff(b[:, 0])) + 1]
        total[b[offset, 0]] += np.add.reduceat(z_norm, offset, axis=0)
    if write_records:
        np.save(WORK / "records.npy", z)
    return count, unit(total), len(ids)


def mapping(split, root, raw, train, table, targets):
    local = embeddings(root.parent)
    items = np.load(raw / "hist-items.npy")
    idx = np.load(raw / "hist-idx.npy")
    cat = np.load(raw / "hist-cat.npy")
    aligned = (
        (items < len(train))
        & (train[items.clip(max=len(train) - 1)] >= 0)
        & (idx >= 0)
        & ~np.isin(items, targets)
    )
    cand = np.flatnonzero(aligned)
    rng = np.random.default_rng(301766)
    chosen = rng.choice(cand, min(40000, len(cand)), replace=False)
    use = chosen[8192:]
    hold = chosen[:8192]
    A, B = unit(table[train[items[use]]]), unit(local[idx[use]])
    U, _, V = np.linalg.svd(A.T @ B, full_matrices=False)
    rotation = (U @ V).astype("f4")
    aa, bb = unit(table[train[items[hold]]]), unit(local[idx[hold]])
    metrics = dict(
        train_mapping_items=len(use),
        held_mapping_items=len(hold),
        unrotated_cos=float(np.mean(np.sum(aa * bb, axis=1))),
        rotated_cos=float(np.mean(np.sum((aa @ rotation) * bb, axis=1))),
    )
    norm = np.linalg.norm(local[idx[use]].astype("f4"), axis=1)
    default = float(np.median(norm))
    length = np.full(128, default, "f4")
    for c in np.unique(cat[use]):
        aligned = cat[use] == c
        if aligned.sum() >= 8:
            length[c] = np.median(norm[aligned])
    return rotation, length, metrics


def make_sham(items, category, support, vector):
    # Preserve category and exact donor count at low degree, a dyadic interval thereafter.
    bins = np.where(support <= 12, support, 13 + np.floor(np.log2(support)).astype("i4"))
    group = category.astype("i8") * 128 + bins
    rng = np.random.default_rng(651980)
    order = rng.permutation(len(items))
    order = order[np.argsort(group[order], kind="stable")]
    st = np.r_[0, np.flatnonzero(np.diff(group[order])) + 1]
    nn = np.diff(np.r_[st, len(order)])
    oth = order.copy()
    for a, n in zip(st, nn):
        oth[a : a + n] = np.roll(order[a : a + n], n // 2)
    donor = np.empty(len(items), "i4")
    donor[order] = oth
    assert np.array_equal(group, group[donor])
    return vector[donor], items[donor], int(np.sum(donor == np.arange(len(items))))


def main():
    targets = np.load(WORK / "targets.npy")
    cat = np.full(len(targets), -1, "i4")
    for split in ["test", "val"]:
        folder = WORK / split
        hi = np.load(folder / "hist-items.npy")
        code = np.load(folder / "hist-cat.npy")
        j = np.searchsorted(hi, targets)
        ok = (j < len(hi)) & (hi[j.clip(max=len(hi) - 1)] == targets)
        cat[ok] = code[j[ok]]
    assert (cat >= 0).all()
    source = sorted((WORK / "parts").glob("*.npy"))
    assert len(source) == 512
    z = np.concatenate([np.fromfile(s, dtype="i4").reshape(-1, 16) for s in source])
    train = inverse()
    table = embeddings(RAW_TRAIN)
    n, v, seen = sum_vectors(table, z, cat, len(targets))
    del z
    report = {}
    np.save(WORK / "n-all.npy", n)
    for split, root in [("val", VAL), ("test", TEST)]:
        raw = WORK / split
        rot, length, alignment = mapping(split, root, raw, train, table, targets)
        np.save(raw / "rotation.npy", rot)
        reports = {}
        for name in ["genuine"] + (["masked"] if split == "val" else []):
            wanted = np.load(raw / (name + ".npy"))
            rows = np.searchsorted(targets, wanted)
            counts = n[rows]
            ok = counts >= 2
            j = rows[ok]
            ii = targets[j]
            group = cat[j]
            nn = counts[ok]
            vec = unit(v[j] @ rot) * length[group, None]
            shuffled, assigned, unchanged = make_sham(ii, group, nn, vec)
            centers = np.zeros((len(ii), 128), "f4")
            for c in np.unique(group):
                m = group == c
                qq = vec[m].sum(0, dtype="f8")[None, :] - vec[m]
                centers[m] = unit(qq) * length[c]
            prefix = "" if name == "genuine" else "masked-"
            for key, x in [
                ("items", ii),
                ("n_donors", nn),
                ("real", vec),
                ("sham", shuffled),
                ("center", centers),
                ("sham_item", assigned),
                ("cat", group),
            ]:
                np.save(raw / (prefix + key + ".npy"), x)
            r = dict(
                targets=len(wanted),
                one_or_more=int((counts >= 1).sum()),
                two_or_more=int(ok.sum()),
                three_or_more=int((counts >= 3).sum()),
                five_or_more=int((counts >= 5).sum()),
                ten_or_more=int((counts >= 10).sum()),
                same_sham_assignment=unchanged,
                donor_histogram=np.bincount(np.minimum(counts, 16), minlength=17).tolist(),
            )
            if name == "genuine":
                occ = np.load(raw / "genuine_occurrences.npy")
                r.update(
                    missing_occurrences=int(occ.sum()),
                    supported_occurrences=int(occ[ok].sum()),
                    one_or_more_occurrences=int(occ[counts >= 1].sum()),
                )
            reports[name] = r
        report[split] = dict(alignment=alignment, groups=reports)
    save(
        HERE / "support.json",
        dict(support_min_distinct_buyers=2, unique_source_neighbor_indices=seen, splits=report),
    )
    print("SUPPORT", report, flush=True)


if __name__ == "__main__":
    main()

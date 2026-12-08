"""Reconstruct sampled days from raw archives and verify subset retrieval."""
import json

import numpy as np
import polars as pl

from .data import (
    DAY, DAYS, HERE, INDEX, KEYS, OFFICIAL_END, ROSTER, SOURCE_END, WORK, cutoffs,
)
from .features import NAMES, TABLES
from experiments.neural_fulltrain_20261117.compare import digest


def audit_source(bank, end, seed):
    inspected = bank.sample(96, seed=seed).sort(KEYS)
    buyers, _, _ = cutoffs()
    paths = sorted(json.loads(ROSTER.read_text()).values())
    c = [*KEYS, INDEX]
    raw = (pl.scan_parquet(paths).filter(pl.col("timestamp").is_between(end-DAYS*DAY, end-1)
            & (pl.col("user_id") > 0) & ~pl.col("user_id").is_in(buyers.implode())
            & pl.col("item_id").list.eval(pl.element().is_in(inspected["item_id"].implode())).list.any())
          .select("timestamp", "user_id", *c).explode(c)
          .filter((pl.col(INDEX) >= 0) & pl.col("item_id").is_in(inspected["item_id"].implode()))
          .join(inspected.select(KEYS).lazy(), on=KEYS, how="inner").collect())
    assert raw["timestamp"].min() >= end - DAYS * DAY and raw["timestamp"].max() < end
    assert not np.intersect1d(raw["user_id"], buyers).size
    d = {}
    for ts, _, item, cat, ix in raw.iter_rows():
        state = d.setdefault((item, cat), [0, 0, ix])
        assert state[2] == ix
        state[0] += 1
        state[1] |= 1 << ((end - ts - 1) // DAY)
    for item, cat, ix, mask, n in inspected.iter_rows():
        assert d[item, cat] == [n, mask, ix]
    return {"validated_item_category_tuples": len(inspected), "source_rows_checked": len(raw),
            "last_source_timestamp_in_sample": raw["timestamp"].max()}


def basis(mask):
    count = mask.bit_count()
    near = mask & 3
    mid = mask & 28
    distant = mask >> 5
    return [bool(near and not (mask >> 2)), bool(not near and count >= 2),
            bool(near and not mid and distant), near.bit_count() / count,
            bool(near and mid and distant), (mask & -mask).bit_length() - 1]


def audit_cosines(root, seed):
    b = np.memmap(root / "bank.rows", mode="r", dtype=np.uint32).reshape(-1, 5 + TABLES)
    q = np.memmap(root / "query.rows", mode="r", dtype=np.uint32).reshape(-1, 5 + TABLES)
    bv = np.memmap(root / "bank.vec", mode="r", dtype=np.int8).reshape(-1, 128)
    qv = np.memmap(root / "query.vec", mode="r", dtype=np.int8).reshape(-1, 128)
    feats = np.memmap(root / "features.f32", mode="r", dtype=np.float32).reshape(-1, len(NAMES))
    rng = np.random.default_rng(seed)
    chosen = np.r_[rng.choice(np.flatnonzero(feats[:, 0] > 0), 24, replace=False),
                   rng.choice(np.flatnonzero(feats[:, 0] == 0), 8, replace=False)]
    exact_maxima, approx_maxima, near_any = [], [], []
    recovered_at_91 = []
    for count, idx in enumerate(chosen):
        item, category = q[idx, :2]
        if not qv[idx].any() or category > 1000:
            np.testing.assert_array_equal(feats[idx], 0.)
            continue
        siblings = np.flatnonzero(b[:, 1] == category)
        pool = []
        capped = 0
        for t in range(TABLES):
            j = siblings[b[siblings, 5+t] == q[idx, 5+t]]
            if len(j) > 128:
                capped += 1
                shift = ((int(item) * 2654435761 + 29*t) % 1009) / 1009
                j = j[((np.arange(128) + shift) * (len(j) / 128)).astype(int)]
            pool.extend(j)
        pool = np.unique(np.asarray(pool, dtype=np.int64))
        pool = pool[b[pool, 0] != item]
        v = qv[idx].astype(np.float64)
        v /= np.linalg.norm(v)

        def scores(ids):
            if not len(ids):
                return np.array([], dtype=np.float64)
            refs = bv[ids].astype(np.float32)
            return (refs @ v) / np.linalg.norm(refs, axis=1).clip(1.)

        exact = scores(pool)
        incl = exact >= .8
        s, loc = exact[incl], pool[incl]
        expected = np.zeros(len(NAMES))
        expected[0], expected[-1] = len(loc), capped
        if len(s):
            keep = np.lexsort((loc, -s))[:24]
            s, loc = s[keep], loc[keep]
            w = np.exp(10*(s - .8))
            w /= w.sum()
            shows = b[loc, 2]
            before, shuffled = b[loc, 3], b[loc, 4]
            expected[1:6] = [s.max(), w @ s, w @ np.log1p(shows),
                             w @ np.array([int(a).bit_count() for a in before]), (s >= .91).sum()]
            expected[6:12] = w @ np.array([basis(int(a)) for a in before])
            expected[12:18] = w @ np.array([basis(int(a)) for a in shuffled])
        np.testing.assert_allclose(feats[idx], expected, atol=2e-5, rtol=2e-5)
        if count < 12 and len(siblings):
            # Exhaustive same-category leave-ID-out check of the approximate search.
            siblings = siblings[b[siblings, 0] != item]
            exact_upper = max((scores(siblings[a:a+16384]).max(initial=0.)
                               for a in range(0, len(siblings), 16384)), default=0.)
            exact_maxima.append(float(exact_upper))
            approx_maxima.append(float(expected[1]))
            near_any.append(bool(exact_upper >= .8))
            if exact_upper >= .91:
                recovered_at_91.append(bool(expected[1] >= .91))
    return {"independent_retrieval_reconstructions": len(chosen),
            "exhaustive_nearest_subsample_size": len(exact_maxima),
            "exact_mean_max_cos": float(np.mean(exact_maxima)),
            "approximate_mean_max_cos": float(np.mean(approx_maxima)),
            "exact_near_any": sum(near_any),
            "exact_near91": len(recovered_at_91), "also_observed_approximate_near91": sum(recovered_at_91)}


def main():
    results = {}
    for j, end in enumerate((SOURCE_END, OFFICIAL_END)):
        path = WORK / f"bank{j}.parquet"
        b = pl.read_parquet(path)
        results[j] = {"bank_sha256": digest(path), "measured_sha256": digest(WORK / f"measured{j}.parquet"),
                      **audit_source(b, end, 601+j), **audit_cosines(WORK / str(j), 901+j)}
        print(j, results[j], flush=True)
    (HERE / "audit.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

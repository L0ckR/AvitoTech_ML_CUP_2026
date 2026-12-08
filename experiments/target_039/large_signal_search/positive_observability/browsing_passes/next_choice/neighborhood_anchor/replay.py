"""Independent graph, recipient-label and prior checks against original candidate vectors."""

import hashlib

import numpy as np
import polars as pl

from .fit import VAL, VAL_REPS, targets
from .stage import ARCHIVE, COARSE, HERE, SRC, WORK, Shard, parts, save, vectors


def main():
    d = dict(np.load(ARCHIVE))
    g = dict(np.load(WORK / "graph.npz"))
    cfg = dict(np.load(HERE / "weights.npz"))
    p = g["prob"]
    pred = dict(np.load(WORK / "priors.npz"))
    off = d["off"]
    size = np.diff(off)
    i = d["i"]
    f = d["f"]
    y = d["y"]
    base = d["b"]
    cluster = np.load(COARSE / "val.npz")["membership"]
    ff = f[off[:-1]]
    old = np.load(SRC / "val.npz")
    sample = np.r_[
        np.random.default_rng(38513).choice(
            np.flatnonzero(old["valid"]), 64, replace=False
        ),
        np.random.default_rng(83821).choice(
            np.flatnonzero(~old["valid"]), 64, replace=False
        ),
    ]
    key = pl.read_parquet(VAL_REPS / "seed42-keys.parquet")
    keyrows = np.lexsort((key["item_id"], key["feed_id"]))
    hidden = np.load(VAL_REPS / "seed42-hidden.npy", mmap_mode="r")
    choice = np.load(VAL / "val-X.npy", mmap_mode="r")
    tg, _count = targets(d, g)
    full = {}
    max_score = 0.0
    max_cos = 0.0
    tested = 0
    for wave in ("fit", "cal", "early", "late"):
        r = np.repeat(d[wave], size)
        gold = tg["surrogate"]
        sent = int(gold[r].sum())
        full[wave] = {
            "target_votes": sent,
            "assigned_to_any_actual_positive": int(gold[r & (y > 0)].sum()),
            "distinct_receivers": int((r & (gold > 0)).sum()),
            "oracle_true_and_normal_overlap_mass": int(
                np.minimum(tg["ordinary"][r], gold[r]).sum()
            ),
        }
    bank = vectors("val")
    for part in parts("val"):
        sh = Shard("val", part)
        for local in np.flatnonzero(np.isin(sh.feed, ff[sample])):
            j = np.searchsorted(ff, sh.feed[local])
            lo, hi = off[j : j + 2]
            sl = slice(lo, hi)
            n = hi - lo
            rs = slice(sh.offset[local], sh.offset[local + 1])
            order = np.argsort(sh.iid[rs])
            np.testing.assert_array_equal(sh.iid[rs][order], i[sl])
            idx = sh.idx[rs][order]
            v = bank[np.maximum(idx, 0)].astype("f8")
            v[idx < 0] = 0.0
            v /= np.linalg.norm(v, axis=1, keepdims=True).clip(1)
            cs = v @ v.T
            lp = p[sl]
            gold_votes = np.zeros(n)
            for a in range(n):
                ix = np.flatnonzero(
                    (cluster[sl] == cluster[lo + a])
                    & (i[sl] != i[lo + a])
                    & (cs[a] >= 0.90)
                )
                if len(ix):
                    re = ix[np.lexsort((i[sl][ix], -cs[a, ix]))][0]
                    if lo + re != g["neighbor"][lo + a]:
                        # Numerically identical int8 directions may tie after f32 accumulation.
                        stored = g["neighbor"][lo + a] - lo
                        assert stored in ix and abs(cs[a, stored] - cs[a, re]) < 2e-6
                        re = stored
                    max_cos = max(max_cos, float(abs(cs[a, re] - g["radius"][lo + a])))
                    if y[lo + a]:
                        gold_votes[re] += 1
                else:
                    assert g["neighbor"][lo + a] < 0
            np.testing.assert_array_equal(gold_votes, tg["surrogate"][sl])
            rank = np.argsort(np.argsort(-base[sl], kind="stable")) + 1
            perm = g["shuff"][sl] - lo
            np.testing.assert_array_equal(
                np.searchsorted([1, 5, 10, 20, 50, 100], rank),
                np.searchsorted([1, 5, 10, 20, 50, 100], rank[perm]),
            )
            b = base[sl].astype("f8")
            bc = b - b.mean()
            X = np.column_stack(
                [
                    hidden[keyrows[sl]],
                    choice[sl],
                    g["stat"][sl],
                    bc,
                    np.log(lp),
                    np.full(n, np.log(n)),
                    bc**2,
                ]
            )
            scaled = ((X - cfg["mean"]) / cfg["sd"]).clip(-6, 6)
            edge = g["neighbor"][sl] >= 0
            mass = lp[edge].sum()
            for arm in ("surrogate", "ordinary", "sham"):
                vs = b + scaled @ cfg[arm]
                q = np.exp(vs - vs.max())
                q /= q.sum()
                expected = 0.98 * (mass * q + lp * (~edge)) + 0.02 * lp
                err = np.max(abs(expected - pred[arm][sl]))
                max_score = max(max_score, float(err))
            tested += n
    assert max_score < 1e-6 and max_cos < 3e-6
    save(
        "audit",
        {
            "slates": len(sample),
            "candidates": tested,
            "max_prior_error": max_score,
            "max_cosine_error": max_cos,
            "label_support": full,
            "weights_sha256": hashlib.sha256(
                (HERE / "weights.npz").read_bytes()
            ).hexdigest(),
        },
    )


if __name__ == "__main__":
    main()

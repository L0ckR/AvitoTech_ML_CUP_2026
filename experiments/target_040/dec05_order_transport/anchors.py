"""Transfer old order between exact anchors A and B to a distinct candidate C."""

import argparse
import json
from functools import lru_cache
import numpy as np
from ..dec04_signal.competition import normalized
from .retrieve import OUT, TOP_MULTI, half
from .score import read

COMMON = (
    "anchor_count",
    "closest_anchor",
    "class_match",
    "user_cosine",
    "rank_predicted_by_source_teacher",
    "rank_predicted_by_current_teacher",
    "donor_predicted_agreement",
)
ANGLES = (
    "raw_kernel",
    "residual_kernel",
    "residual_dot",
    "residual_category",
    "rank_pair_extremes",
    "residual_buyer",
    "residual_agreement",
    "residual_unique_direction",
)


def main(split):
    z = np.load(OUT / "roster.npz")
    docs = z["source_docs"]
    held = z["held"]
    off, emb, ind, cid, cat, u, rank, scalar = [
        read("source", k)
        for k in ("off", "emb", "inv", "cid", "cat", "u", "rank", "scalar")
    ]

    @lru_cache(maxsize=2048)
    def source(d):
        i = np.searchsorted(docs, d)
        p, q = off[i : i + 2]
        return cid[p:q], rank[p:q], scalar[p:q], u[i]

    if split == "held":
        qind = np.searchsorted(docs, held)
        qo, em, ii, keys, cats, us, base = off, emb, ind, cid, cat, u, scalar
    else:
        qo, em, ii, keys, cats, us, base = [
            read(split, k) for k in ("off", "emb", "inv", "cid", "cat", "u", "scalar")
        ]
        qind = np.arange(len(qo) - 1)
    ix = np.r_[0, np.cumsum(qo[qind + 1] - qo[qind])]
    v = np.load(OUT / f"{split}-neighbors.npz")
    near = v["docs"]
    dw = v["weights"]
    out = np.zeros((ix[-1], len(COMMON) + 2 * len(ANGLES)), "f4")
    cnt = dict(
        donor_sets=0, anchors=0, changed_under_permutation=0, eligible_target_rows=0
    )
    for i, qi in enumerate(qind):
        lo, hi = qo[qi : qi + 2]
        q = keys[lo:hi]
        side = half(q)
        e = normalized(em[ii[lo:hi]])
        cc = cats[lo:hi]
        sr = base[lo:hi]
        for b in range(2):
            target = np.flatnonzero(side == b)
            anchor = np.flatnonzero(side != b)
            summed = 0.0
            dest = np.zeros((len(target), out.shape[1]), "f4")
            if not len(target):
                continue
            for k in range(TOP_MULTI):
                d = near[i, b, k]
                if d < 0:
                    continue
                previous, rank0, teacher, du = source(int(d))
                same, a, h = np.intersect1d(q[anchor], previous, return_indices=True)
                ak = anchor[a]
                assert len(ak) >= 2 and not np.isin(q[target], same).any()
                r = rank0[h]
                r = r - r.mean()
                pr = teacher[h]
                pr = pr - pr.mean()
                cur = sr[ak] - sr[ak].mean()
                res = r - pr
                rng = np.random.default_rng(116831 + int(d) * 3851 + i * 113 + b)
                perm = rng.permutation(len(ak))
                cnt["anchors"] += len(ak)
                cnt["changed_under_permutation"] += int(
                    (perm != np.arange(len(ak))).sum()
                )
                cnt["donor_sets"] += 1
                mat = e[target] @ e[ak].T
                peak = mat.max(1)
                sim = np.exp(12 * (mat - peak[:, None]))
                w = sim / sim.sum(1, keepdims=True)
                sc = cc[target, None] == cc[ak][None, :]
                cw = w * sc
                cw /= cw.sum(1, keepdims=True).clip(min=1e-8)
                user_cos = us[qi] @ du
                # The sign of each donor's utility is learned from its observed order among exact anchors only.
                controls = np.column_stack(
                    (
                        np.full(len(target), len(ak)),
                        peak,
                        sc.any(1),
                        np.full(len(target), user_cos),
                        w @ pr,
                        w @ cur,
                        np.full(
                            len(target),
                            float(
                                pr
                                @ cur
                                / (np.linalg.norm(pr) * np.linalg.norm(cur) + 1e-5)
                            ),
                        ),
                    )
                )

                def feats(rv, dv):
                    agree = float(
                        rv @ cur / (np.linalg.norm(rv) * np.linalg.norm(cur) + 1e-5)
                    )
                    dot = mat @ dv / np.sqrt(len(ak))
                    best = np.argmax(rv)
                    worst = np.argmin(rv)
                    margin = (mat[:, best] - mat[:, worst]) * (rv[best] - rv[worst])
                    return np.column_stack(
                        (
                            w @ rv,
                            w @ dv,
                            dot,
                            cw @ dv,
                            margin,
                            (w @ dv) * user_cos,
                            (w @ dv) * agree,
                            dot * (1 - np.mean(e[ak], axis=0) @ np.mean(e[ak], axis=0)),
                        )
                    )

                wt = float(dw[i, b, k])
                dest += wt * np.column_stack(
                    (controls, feats(r, res), feats(r[perm], res[perm]))
                )
                summed += wt
            if summed:
                out[ix[i] + target] = dest / summed
                cnt["eligible_target_rows"] += len(target)
    np.save(OUT / f"{split}-anchors.npy", out)
    (OUT / f"{split}-anchors.json").write_text(json.dumps(cnt, indent=2) + "\n")
    print(split, cnt, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", nargs="+")
    a = p.parse_args()
    for s in a.split:
        main(s)

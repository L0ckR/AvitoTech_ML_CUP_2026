"""Held chronological production choices with the original conditional model and a coarse predecessor."""

import numpy as np

from .stage import NA, OBS, SRC, Shard, candidate, cluster, predicted, save, vectors


def main():
    m = dict(np.load(SRC / "model.npz"))
    roster = np.load(SRC / "roster.npy")
    bank = vectors("train")
    held = roster[roster[:, 7] == 2]
    stats = {k: [] for k in ("base", *OBS)}
    n_support = 0
    mass = []
    same = []
    last = -1
    for part, g, feed, uid, a, b, _, split, n, gap, time, strict in held:
        if part != last:
            sh = Shard("train", part)
            last = part
        ix = np.arange(n + 1)
        s = slice(sh.offset[g], sh.offset[g + 1])
        ids = sh.iid[s]
        assert sh.feed[g] == feed and sh.uid[g] == uid
        c = candidate(sh, g, ix, bank)
        # This arm's static model is strictly trained before the buyer-disjoint source holdout.
        base = (
            np.clip((c["static"] - m["real_center"][:NA]) / m["real_scale"][:NA], -6, 6)
            @ m["real_coef"][:NA]
        )
        lb, grp, dist, p = cluster(c, base)
        _, obs, detail = predicted(c, base, ids, dist, grp, p, m, int(a))
        n_support += int(detail["supported"])
        mass.append(detail["mass"])
        same.append(int(lb[b] == lb[a]))
        for k, adj in [("base", 0.0), *obs.items()]:
            score = base.astype("f8") + adj
            score[a] = -np.inf
            rank = 1 + np.sum(
                (score > score[b]) | ((score == score[b]) & (ids < ids[b]))
            )
            logp = (score[b] - np.max(score)) - np.log(
                np.exp(score - np.max(score)).sum()
            )
            stats[k].append((1 / rank, rank == 1, -logp))
    out = {
        k: {
            "mrr": np.mean(v, axis=0)[0],
            "top1": np.mean(v, axis=0)[1],
            "nll": np.mean(v, axis=0)[2],
        }
        for k, v in stats.items()
    }
    save(
        "source",
        {
            "menus": len(held),
            "supported": n_support,
            "same_group_next": float(np.mean(same)),
            "mean_true_group_mass": float(np.mean(mass)),
            "scores": out,
        },
    )


if __name__ == "__main__":
    main()

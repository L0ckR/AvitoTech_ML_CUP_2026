"""Force a direct within-category choice between covered items using history affinity."""

import json
import numpy as np

from experiments.target_039.position_permutation.mid_refit.evaluate import reference
from experiments.neural_fulltrain_20261117.compare import per_feed_ndcg
from .measure import FIT_END, TUNE_END, HERE, fit, materialize


def groups(rows, supported):
    feeds = rows["feed_id"].to_numpy()
    cat = rows["category_id"].to_numpy()
    order = np.lexsort((cat[supported], feeds[supported]))
    ix = np.flatnonzero(supported)[order]
    bounds = np.flatnonzero((np.diff(feeds[ix]) != 0) | (np.diff(cat[ix]) != 0)) + 1
    return [g for g in np.split(ix, bounds) if len(g) > 1]


def main():
    data, rows, size, x, sham, sup = materialize()
    feed = rows["feed_id"].to_numpy()
    target = rows["target"].to_numpy()
    item = rows["item_id"].to_numpy()
    time = np.repeat(data["timestamp"].to_numpy(), size)
    uid = np.repeat(data["user_id"].to_numpy(), size)
    held = time > FIT_END
    known = np.unique(uid[held & (uid > 0)])
    train = ~held & ~np.isin(uid, known)
    all_groups = groups(rows, sup)
    fit_groups = [g for g in all_groups if train[g[0]] and 0 < target[g].sum() < len(g)]
    fit_rows = np.concatenate(fit_groups)
    n = np.array([len(g) for g in fit_groups])
    offset = np.r_[0, np.cumsum(n)[:-1]]
    full, meta, _, baseline, *_ = reference()
    np.testing.assert_array_equal(full["item_id"].to_numpy(), item[held])
    original = np.zeros(len(rows), int)
    original[held] = baseline
    scores = {"incumbent": original}
    out = {"fit_groups": len(fit_groups), "holdout": {}}
    for name, xx in (("true", x), ("sham", sham)):
        b = fit(
            xx[fit_rows].astype(np.float64),
            offset,
            n,
            np.zeros(len(fit_rows)),
            target[fit_rows],
        )
        utility = xx @ b
        rank = original.copy()
        for g in all_groups:
            if not held[g[0]]:
                continue
            order = np.lexsort((item[g], -utility[g]))
            rank[g[order]] = np.sort(rank[g])[::-1]
        scores[name] = rank
    for wave, mask in (("early", held & (time <= TUNE_END)), ("late", time > TUNE_END)):
        q = {
            arm: per_feed_ndcg(feed[mask], target[mask], rk[mask])[1]
            for arm, rk in scores.items()
        }
        auc = {}
        pair_groups = [
            g for g in all_groups if mask[g[0]] and 0 < target[g].sum() < len(g)
        ]
        for arm, rk in scores.items():
            aucs = {}
            for g in pair_groups:
                pos = target[g].astype(bool)
                aucs.setdefault(int(feed[g[0]]), []).append(
                    float((rk[g[pos], None] > rk[g[~pos]][None, :]).mean())
                )
            auc[arm] = np.mean([np.mean(a) for a in aucs.values()]).item()
        top = np.repeat(size, size)
        out["holdout"][wave] = {
            "feeds": len(q["true"]),
            "feeds_with_real_choice": len(aucs),
            "real_choice_groups": len(pair_groups),
            "auc_mean_per_feed": auc,
            "forced_ndcg": {arm: float(vals.mean()) for arm, vals in q.items()},
            "forced_delta": float((q["true"] - q["incumbent"]).mean()),
            "top1_changed": int(
                ((scores["true"] == top) & (original != top) & mask).sum()
            ),
        }
    (HERE / "direct_choice.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out, flush=True)


if __name__ == "__main__":
    main()

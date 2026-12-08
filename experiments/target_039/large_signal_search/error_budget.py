"""Measure attainable gain by moving the nearest observed positive to the top."""
import json
from pathlib import Path

import numpy as np
from experiments.neural_fulltrain_20261117.compare import per_feed_ndcg
from experiments.target_039.position_permutation.mid_refit.evaluate import reference


def main():
    rows, meta, _, ranks, _, _, _ = reference()
    f, y = (rows[k].to_numpy() for k in ("feed_id", "target"))
    gids, base = per_feed_ndcg(f, y, ranks)
    order = np.lexsort((-ranks, f))
    n = meta["size"].to_numpy().astype(np.int64)
    starts = np.r_[0, np.cumsum(n)[:-1]]
    assert np.array_equal(f[order][starts], gids)
    y = y[order]
    positions = np.arange(len(f)) - np.repeat(starts, n)
    nearest = np.minimum.reduceat(np.where(y > 0, positions, len(y)), starts)
    assert np.all(nearest < n)
    discount = 1 / np.log2(np.arange(n.max()) + 2.)
    idcg = np.r_[0., np.cumsum(discount)][np.add.reduceat(y, starts).astype(int)]
    # All candidates preceding the first positive are negative. Only its DCG contribution changes.
    gain = (1. - discount[nearest]) / idcg
    verified = ranks.copy()
    verified[order[starts + nearest]] = n + 1
    _, all_oracle = per_feed_ndcg(f, rows["target"].to_numpy(), verified)
    np.testing.assert_allclose(base + gain, all_oracle, atol=1e-12, rtol=0)
    result = {}
    for wave, flag in (("early", True), ("late", False)):
        hold = meta["tuning"].to_numpy() == flag
        groups = {}
        for name, a, b in (("1", 0, 1), ("2-5", 1, 5), ("6-10", 5, 10),
                           ("11-30", 10, 30), ("31+", 30, np.inf)):
            mask = hold & (nearest >= a) & (nearest < b)
            groups[name] = {"feeds": int(mask.sum()),
                            "gain_weighted_over_all_feeds": float(gain[mask].sum() / hold.sum())}
        result[wave] = {"feeds": int(hold.sum()), "ndcg": float(base[hold].mean()),
                        "first_positive_position": groups}
    Path(__file__).with_name("error_budget.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()

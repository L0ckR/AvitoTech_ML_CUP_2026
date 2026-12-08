"""Verify the full release composition at unchanged checkpoint order without using new predictions."""

import numpy as np
from .data import HERE, write
from .evaluate import official_raw
from ..choice_expert.evaluate import TUNE_END, ranked_metrics


def main():
    raw, p = official_raw(active=())
    current = p["current"]
    for arm in ["old", "new", "random", "new_minus_old", "new_minus_random"]:
        np.testing.assert_array_equal(current, p[arm])
    ff, ii, tt, yy = [
        raw[k].to_numpy() for k in ["feed_id", "item_id", "timestamp", "target"]
    ]
    waves = {}
    for name, mask in [("early", tt <= TUNE_END), ("late", tt > TUNE_END)]:
        waves[name] = dict(
            ndcg=float(
                ranked_metrics(current[mask], ff[mask], ii[mask], yy[mask])[0].mean()
            ),
            candidate_rows=int(mask.sum()),
        )
    write(
        HERE / "identity.json",
        dict(rows=len(raw), max_null_difference=0.0, waves=waves),
    )
    print(waves, flush=True)


if __name__ == "__main__":
    main()

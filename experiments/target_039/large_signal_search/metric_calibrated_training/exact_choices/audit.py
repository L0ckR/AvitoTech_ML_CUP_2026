"""Numerical oracle for crossings, permanent ties, and convolution optimization."""
import json
from pathlib import Path
import numpy as np
from .path import LEFT, RIGHT, WIDTH, PENALTY, path, smoothed_choice


def ndcg(score, item, y):
    ix = np.lexsort((item, y, -score))
    discount = 1. / np.log2(np.arange(len(score)) + 2.)
    return (y[ix] @ discount) / discount[:int(y.sum())].sum() if y.sum() else 1.


def main():
    rng = np.random.default_rng(20261120)
    gap, gain, points = 0., 0., 0
    for _ in range(120):
        n = rng.integers(2, 26)
        item = rng.permutation(n)
        y = rng.integers(0, 2, n)
        b = rng.integers(-9, 10, n).astype(float) / 4.
        x = rng.integers(-4, 5, n).astype(float) / 4.
        curve = path(b, x, item, y)
        edges = np.r_[LEFT, curve.locations, RIGHT]
        mids = (edges[1:] + edges[:-1]) / 2.
        actual = np.array([ndcg(b + a*x, item, y) for a in mids])
        measured = curve.initial + np.r_[0., np.cumsum(curve.changes)]
        gap = max(gap, np.max(np.abs(measured-actual)))
        points += len(actual)
        opt = smoothed_choice(curve.locations, curve.changes, 1)
        query = np.r_[opt, np.linspace(-1., 1., 401)]
        distances = np.maximum(0., np.minimum(edges[1:], query[:, None] + WIDTH)
                                  - np.maximum(edges[:-1], query[:, None] - WIDTH))
        accuracy = (distances @ actual)/(2*WIDTH) - PENALTY*query**2
        gain = max(gain, accuracy.max()-accuracy[0])
    assert gap < 1e-13 and gain < 1e-12
    result=dict(slates=120,rank_intervals=points,max_full_ndcg_error=gap,
                max_optimisation_shortfall_to_independent_grid=gain)
    print(result)
    (Path(__file__).with_name("audit.json")).write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()

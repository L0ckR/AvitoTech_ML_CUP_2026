"""Small synthetic checks of H1 grouping, gate, score parity and pair symmetry."""

import numpy as np

from h1_features import FEATURES, feed_geometry, group_folds, mirrored_training_pairs, swapped_scores


def main():
    rng = np.random.default_rng(20261117)
    for count in (1, 2, 5, 29, 30, 31, 100, 300):
        items = rng.permutation(np.arange(1, count + 1))
        nn = rng.integers(-3, 4, size=(count, 3)).astype(float)
        cb, lg = rng.normal(size=count), rng.normal(size=count)
        order, pairs, features, audit = feed_geometry(nn, cb, lg, items)
        reference = []
        for seed in range(3):
            sorted_items = sorted(range(count), key=lambda i: (-nn[i, seed], items[i]))
            values = np.empty(count)
            for position, index in enumerate(sorted_items):
                values[index] = count - position
            reference.append(values)
        mean = np.mean(reference, axis=0)
        expected = np.asarray(sorted(range(count), key=lambda i: (-mean[i], items[i])))
        assert np.array_equal(order, expected)
        no_swap = swapped_scores(order, pairs, np.zeros(len(pairs)))
        assert np.array_equal(np.argsort(-no_swap), expected)
        assert len(np.unique(pairs)) == pairs.size
        assert features.shape == (len(pairs), len(FEATURES)) and np.isfinite(features).all()
        x, y, weights = mirrored_training_pairs(features, pairs, rng.integers(2, size=count))
        half = len(y) // 2
        if half:
            assert np.array_equal(x[:half], -x[half:])
            assert np.array_equal(y[:half], 1 - y[half:])
            assert np.isclose(weights.sum(), 1)
            assert np.allclose(np.average(x, axis=0, weights=weights), 0)
        changed = swapped_scores(order, pairs, -np.ones(len(pairs)))
        assert np.array_equal(np.sort(changed), np.arange(1, count + 1))
        for a, b in pairs:
            assert changed[a] == no_swap[b] and changed[b] == no_swap[a]
        inactive = np.setdiff1d(np.arange(count), pairs.flatten())
        assert np.array_equal(changed[inactive], no_swap[inactive])
    ids = np.arange(100)
    users = np.r_[np.repeat(np.arange(1, 21), 3), np.zeros(40)]
    folds, groups = group_folds(ids, users)
    assert np.array_equal(folds, group_folds(ids, users)[0])
    assert len(np.unique(groups[users == 0])) == 40
    for fold in range(3):
        assert not set(groups[folds == fold]) & set(groups[folds != fold])
    print("PASS: exact ensemble order, frozen disjoint gate, pair symmetry, feed weights, user-group OOF isolation")


if __name__ == "__main__":
    main()

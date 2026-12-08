"""Verify the Gaussian expected full NDCG gradient using a separate deterministic integral."""

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.special import ndtr
from .run import HERE, kernel, save


def expected(scores, labels, sigma):
    n = len(scores)
    k = int(labels.sum())
    d = 1 / np.log2(np.arange(n) + 2)
    if not k:
        return 1.0
    nodes, weights = hermgauss(80)
    weights /= np.sqrt(np.pi)
    total = 0.0
    for j in np.flatnonzero(labels):
        # Condition on this item's noisy score. Each competitor independently exceeds it.
        pivot = scores[j] + np.sqrt(2) * sigma * nodes
        probabilities = ndtr((np.delete(scores, j)[None, :] - pivot[:, None]) / sigma)
        dist = np.ones((len(nodes), 1))
        for p in probabilities.T:
            next_dist = np.zeros((len(nodes), dist.shape[1] + 1))
            next_dist[:, :-1] += dist * (1 - p[:, None])
            next_dist[:, 1:] += dist * p[:, None]
            dist = next_dist
        total += weights @ (dist @ d)
    return total / d[:k].sum()


def main():
    records = []
    rng = np.random.default_rng(81026)
    for n, k, sigma in [(2, 1, 0.43), (4, 1, 0.28), (5, 2, 0.55), (8, 3, 0.31), (8, 5, 0.75)]:
        score = rng.normal(0, 0.6, n)
        label = np.arange(n) < k
        eps = 1.0e-5
        ref = []
        for j in range(n):
            v = np.zeros(n)
            v[j] = eps
            ref.append((expected(score + v, label, sigma) - expected(score - v, label, sigma)) / (2 * eps))
        g = kernel(score, label, np.array([0, n]), np.array([81]), sigma, 16384)[:, 4]
        ref = np.asarray(ref)
        absolute = float(np.max(np.abs(ref - g)))
        rel = float(np.linalg.norm(ref - g) / np.linalg.norm(ref))
        assert rel < 0.012, (n, k, rel)
        records.append(
            dict(
                n=n,
                k=k,
                sigma=sigma,
                expected_ndcg=expected(score, label, sigma),
                max_absolute_coordinate_error=absolute,
                relative_gradient_l2_error=rel,
            )
        )
    save(
        HERE / "quadrature.json",
        dict(
            direct_expected_ndcg=True,
            mc_samples=16384,
            quadrature_nodes=80,
            finite_difference=1e-5,
            examples=records,
        ),
    )
    print(records, flush=True)


if __name__ == "__main__":
    main()

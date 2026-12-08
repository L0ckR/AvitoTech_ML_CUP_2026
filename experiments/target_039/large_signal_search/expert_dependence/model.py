"""Estimate class-conditional rank dependence of five frozen expert scores."""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtri

FAMILIES = (
    "r02_source",
    "catboost_source",
    "hstu_source",
    "choice_direct",
    "history_sequence",
)
BINS = 16
EPS = 0.04
MASS = 250.0


def weighted_corr(z, weights):
    mass = weights / weights.sum()
    centered = z - mass @ z
    cov = centered.T @ (mass[:, None] * centered)
    sd = np.sqrt(np.diag(cov)).clip(1e-6)
    corr = cov / np.outer(sd, sd)
    np.fill_diagonal(corr, 1.0)
    return corr


def regularize(corr):
    return (1.0 - EPS) * corr + EPS * np.eye(corr.shape[0])


def log_copula(z, r):
    sign, logdet = np.linalg.slogdet(r)
    assert sign > 0
    precision = np.linalg.inv(r) - np.eye(r.shape[0])
    return -0.5 * (logdet + np.einsum("ij,ij->i", z @ precision, z))


def group_permutation(cells, generator):
    """A uniform permutation inside every cell, with fixed counts."""
    size = len(cells[0])
    source = np.lexsort(tuple(cells))
    target = np.lexsort((generator.random(size), *cells))
    out = np.empty(size, "i4")
    out[target] = source
    assert all(np.array_equal(v, v[out]) for v in cells)
    return out


@dataclass
class Stratum:
    cut: np.ndarray
    marginal: np.ndarray
    normal: np.ndarray
    corr0: np.ndarray
    corr1: np.ndarray
    fake: np.ndarray
    independent: np.ndarray
    fake0: np.ndarray
    strongest: tuple
    positive_rows: int

    def assign(self, x):
        return np.column_stack(
            [np.searchsorted(c, v, side="right") for c, v in zip(self.cut, x.T)]
        )

    def score(self, x):
        bins = self.assign(x)
        indices = np.arange(x.shape[1])
        z0 = self.normal[0, indices, bins]
        z1 = self.normal[1, indices, bins]
        c0 = log_copula(z0, self.corr0)
        c1 = log_copula(z1, self.corr1)
        c10 = log_copula(z1, self.corr0)
        marg = np.log(
            self.marginal[1, indices, bins] / self.marginal[0, indices, bins]
        ).sum(axis=1)
        a, b = self.strongest
        pair = np.zeros_like(self.corr1)
        np.fill_diagonal(pair, 1.0)
        pair[a, b] = pair[b, a] = self.corr1[a, b]
        shared = pair.copy()
        shared[a, b] = shared[b, a] = self.corr0[a, b]
        return {
            "dependence": c1 - c10,
            "label_control": log_copula(z1, self.fake) - log_copula(z1, self.fake0),
            "independent_positive": log_copula(z1, self.independent) - c10,
            "marginal": marg,
            "shared": marg + c10 - c0,
            "joint": marg + c1 - c0,
            "pair": log_copula(z1, pair) - log_copula(z1, shared),
        }


def fit_stratum(x, y, w, cat, fine, rng):
    m, p = x.shape
    cut = np.quantile(x, np.arange(1, BINS) / BINS, axis=0).T.copy()
    bins = np.column_stack(
        [np.searchsorted(c, v, side="right") for c, v in zip(cut, x.T)]
    )
    allbins = np.arange(p)

    def estimate_marginals(label, weight):
        density = []
        for arm in (False, True):
            select = label == arm
            mass = weight[select]
            mass = mass / mass.mean()
            counts = np.stack(
                [
                    np.bincount(column, weights=mass, minlength=BINS)
                    for column in bins[select].T
                ]
            )
            counts += 2.0
            density.append(counts / counts.sum(axis=1, keepdims=True))
        prob = np.stack(density)
        q = (np.cumsum(prob, axis=-1) - 0.5 * prob).clip(1e-5, 1.0 - 1e-5)
        return prob, ndtri(q)

    marginal, normal = estimate_marginals(y, w)

    def covariances(label, weight, qt):
        cor = []
        for flag in (False, True):
            select = label == flag
            z = qt[int(flag), allbins, bins[select]]
            cor.append(weighted_corr(z, weight[select]))
        mixture = label.sum() / (label.sum() + MASS)
        return regularize(cor[0]), regularize(
            mixture * cor[1] + (1.0 - mixture) * cor[0]
        )

    r0, r1 = covariances(y, w, normal)
    perm = group_permutation((cat, fine), rng)
    yy, ww = y[perm], w[perm]
    _, qn = estimate_marginals(yy, ww)
    f0, f1 = covariances(yy, ww, qn)
    zp = normal[1, allbins, bins[y]]
    independent = np.stack([v[rng.permutation(len(v))] for v in zp.T], axis=1)
    rf = weighted_corr(independent, w[y])
    mix = float(y.sum() / (y.sum() + MASS))
    ri = mix * regularize(rf) + (1.0 - mix) * r0
    aa, bb = np.triu_indices(p, 1)
    winner = np.argmax(abs(r1[aa, bb] - r0[aa, bb]))
    return Stratum(
        cut,
        marginal,
        normal,
        r0,
        r1,
        f1,
        ri,
        f0,
        (aa[winner], bb[winner]),
        int(y.sum()),
    )

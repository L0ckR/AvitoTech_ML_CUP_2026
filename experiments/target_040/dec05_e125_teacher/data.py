"""E125-only candidate features, source covisitation and raw impression context."""

import numpy as np
from ..dec04_ensemble.mixer import C, HOST, layout, transformed
from ..dec04_readout.ridge import zscore
from ..dec04_signal.competition import load
from .tokens import OUT, SOURCE

DENSITY = C / "dec04_neural/e125-density/density-covis"


def inputs(split):
    f, off, n, g = layout(split)
    cat = load(split, "cand_category_id")
    a = np.load(SOURCE / f"source-{split}.npy")
    z, q = transformed(a, off, n, g)
    cells = g.astype("i8") * 54 + cat
    pop = np.bincount(cells, minlength=len(n) * 54).clip(1)
    cm = np.bincount(cells, weights=z, minlength=len(pop)) / pop
    mu = cm[cells]
    sd = np.sqrt(np.bincount(cells, weights=(z - mu) ** 2, minlength=len(pop)) / pop)[
        cells
    ]
    cols = [
        z,
        q,
        q * q,
        np.tanh(q),
        np.maximum.reduceat(z, off)[g] - z,
        z - mu,
        (z - mu) / sd.clip(0.05),
        np.log1p(pop[cells]),
        np.log1p(n[g]),
        np.log1p(f["H"].to_numpy()[g]),
    ]
    for k in range(1, 6):
        x = np.nan_to_num(load(split, f"cand_f{k}"), nan=0.0, posinf=0.0, neginf=0.0)
        centered = zscore(x, n).clip(-6, 6)
        cols.extend((np.sign(x) * np.log1p(np.abs(x)), centered, centered * np.tanh(q)))
    for folder, suffix, view in [
        (HOST / "dec04_bounded_covis/readout", "features", slice(None)),
        (C / "dec04_signal", "features", slice(None)),
        (C / "dec04_signal", "semantic", slice(None)),
        (HOST / "dec04_transition", "features", slice(None)),
    ]:
        b = np.load(folder / f"{split}-{suffix}.npy", mmap_mode="r")[:, view]
        for j in range(b.shape[1]):
            x = np.nan_to_num(b[:, j].astype("f4"), nan=0, posinf=0, neginf=0)
            cols.append(zscore(x, n).clip(-6, 6))
    features = np.column_stack(cols).clip(-32, 32).astype("f4")
    assert np.isfinite(features).all()
    return f, off, n, g, q, cat, features


def hidden(split, mean, scale, proj, off, n):
    tok = np.load(OUT / f"{split}-tokens.npy", mmap_mode="r")
    y = np.empty((len(tok), 2 * proj.shape[1] + 1), "f4")
    aux = zscore(tok[:, 1].astype("f4"), n)
    for i in range(0, len(n), 384):
        size = n[i : i + 384]
        s = slice(off[i], off[i] + size.sum())
        h = (tok[s, 2:].astype("f4") - mean) @ proj
        h /= scale
        o = size.cumsum() - size
        z = h - np.repeat(np.add.reduceat(h, o, axis=0) / size[:, None], size, axis=0)
        dev = np.sqrt(np.add.reduceat(z * z, o, axis=0) / size[:, None]).clip(0.1)
        y[s] = np.column_stack([h, z / np.repeat(dev, size, axis=0), aux[s]])
    return y.clip(-6, 6)


def bounded_rows(q, off, n, mask, focus=False):
    # All source feeds contribute equally. Approximate the within-feed mean by a rank-stratified sample.
    picked = []
    for i in np.flatnonzero(mask):
        start = off[i]
        count = n[i]
        take = min(int(count), 48)
        ix = np.argsort(q[start : start + count], kind="stable")
        strata = np.minimum(
            count - 1, ((np.arange(take) + 0.5) * count / take).astype("i4")
        )
        if focus and count > take:
            # Keep all leading E125 positions and stratify the rest, identically for every teacher.
            head = 16
            body = take - head
            z = ((np.arange(body) + 0.5) * (count - head) / body).astype("i4")
            strata = np.r_[z, np.arange(count - head, count)]
        picked.append(start + ix[strata])
    return np.concatenate(picked)


def head(x, means, sds, projection, bias):
    xx = np.clip((x - means) / sds, -5, 5)
    nonlin = np.maximum(0, xx @ projection + bias)
    return np.column_stack((np.ones(len(xx), "f4"), xx, nonlin)).astype("f4")

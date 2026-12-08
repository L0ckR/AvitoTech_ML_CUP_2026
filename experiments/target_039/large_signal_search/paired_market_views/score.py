"""Compare a buyer's residual profile with prior demand and exposure for the exact item."""

from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from .factors import project_raw
from .stage import ARCHIVE, COHORT, WORK, hash64, matrix, read, save

NAMES = ("conditional", "sham", "history_only", "demand_only", "supply_only")
QUERY = Path("/tmp/avito-exact-validation-replay")


def view(path, name, nrows):
    ix = read(path, name + "-doc")
    ptr = read(path, name + "-ptr")
    return csr_matrix((np.ones(len(ix), "f4"), ix, ptr), shape=(len(ptr) - 1, nrows))


def audience(graph, terms, profiles):
    sums = (graph[terms] @ profiles).reshape(len(terms), 3, 17)
    count = sums[:, :, -1].copy()
    return sums[:, :, :16] / (10 + count[:, :, None]), count


def main():
    with np.load(ARCHIVE) as z:
        i, off, f = z["i"], z["off"], z["f"]
    feed = read(WORK, "val-feed")
    np.testing.assert_array_equal(feed, f[off[:-1]])
    tg = read(QUERY, "query_item")
    vocab = read(QUERY, "terms")
    np.testing.assert_array_equal(read(QUERY, "query_off"), off)
    assert tg.min() >= 0
    np.testing.assert_array_equal(vocab[tg], i)
    h = matrix("val", "demand")
    s = matrix("val", "shown")
    src = {
        name: view(COHORT, name, len(read(COHORT, "source-uid")))
        for name in ("demand", "shown")
    }
    sel_half = (hash64(i) & 1).astype("i1")
    slate = np.repeat(np.arange(len(feed)), np.diff(off))
    output = np.zeros((len(i), len(NAMES)), "f4")
    coverage = np.zeros((len(i), 3), bool)
    replay = []
    for half in (0, 1):
        coeff = dict(np.load(WORK / f"factors-{half}.npz"))
        target_h, _, target_res = project_raw(h, s, coeff)
        # Only opposite-part IDs enter each buyer's profiles.
        target = np.flatnonzero(sel_half != half)
        row_group = slate[target]
        terms, back = np.unique(tg[target], return_inverse=True)
        assert (hash64(vocab[terms]) & 1 != half).all()
        order = np.argsort(back, kind="stable")
        start = np.r_[0, np.cumsum(np.bincount(back, minlength=len(terms)))]
        perm = read(WORK, f"sham-{half}")
        real = read(WORK, f"res-{half}")
        hist = read(WORK, f"hist-{half}")
        profiles = np.empty((len(real), 3, 17), "f4")
        profiles[:, 0, :16] = real
        profiles[:, 1, :16] = real[perm]
        profiles[:, 2, :16] = hist
        profiles[:, :, -1] = np.any(profiles[:, :, :16] != 0, axis=2)
        features = profiles.reshape(len(real), -1)
        for j in range(0, len(terms), 8192):
            end = min(len(terms), j + 8192)
            selected = terms[j:end]
            past, n_past = audience(src["demand"], selected, features)
            shown, n_shown = audience(src["shown"], selected, features)
            ix = order[start[j] : start[end]]
            item = back[ix] - j
            g = row_group[ix]
            good = (n_past > 0) & (n_shown > 0)
            for c, q in enumerate((target_res, target_res, target_h)):
                delta = past[item, c] - shown[item, c]
                ok = good[item, c] & q[g].any(axis=1)
                output[target[ix], c] = (delta * q[g]).sum(axis=1) * ok
                coverage[target[ix], c] = ok
            for c, part in ((3, past), (4, shown)):
                output[target[ix], c] = (part[item, 0] * target_res[g]).sum(
                    axis=1
                ) * coverage[target[ix], 0]
            if len(replay) < 2 * (half + 1) and (n_past[:, 0] >= 3).any():
                p = np.flatnonzero(n_past[:, 0] >= 3)[0]
                term = selected[p]
                ref = {}
                for name, means in (("demand", past), ("shown", shown)):
                    graph = src[name]
                    docs = graph.indices[graph.indptr[term] : graph.indptr[term + 1]]
                    manual = real[docs].astype("f8")
                    value = manual.sum(axis=0) / (10 + int(manual.any(axis=1).sum()))
                    err = np.max(np.abs(value - means[p, 0]))
                    assert err < 1e-5
                    ref[name] = dict(docs=len(docs), error=float(err))
                replay.append(ref)
    assert np.isfinite(output).all()
    np.testing.assert_allclose(output[:, 0], output[:, 3] - output[:, 4], atol=1e-6)
    np.save(WORK / "val-scores.npy", output)
    np.save(WORK / "val-support.npy", coverage)
    save(
        "score",
        dict(
            rows=len(i),
            columns=NAMES,
            supported=coverage.sum(axis=0).tolist(),
            replay=replay,
        ),
    )
    print("support", coverage.sum(axis=0), flush=True)


if __name__ == "__main__":
    main()

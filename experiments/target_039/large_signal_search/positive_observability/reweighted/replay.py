"""Independently check stored predictions, masked targets and raw-coordinate source gradients."""

import hashlib

import numpy as np

from .fit import NCAT, NCELL, RIDGE, VAL
from .stage import WORK, dump


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def design(x, w):
    z = ((x - w["mean"]) / w["sd"]).clip(-6, 6)
    return np.concatenate(
        (z, np.minimum(z[:, :10] ** 2, 16) * 0.5, np.tanh(z @ w["projection"])), axis=1
    )


def run():
    w = dict(np.load(WORK / "weights.npz"))
    co = w["theta"]
    rng = np.random.default_rng(75432)
    check = {}
    for tag in ("val", "hold", "fit"):
        location = VAL if tag == "val" else WORK
        raw = np.load(location / f"{tag}-X.npy", mmap_mode="r")
        data = None if tag == "val" else dict(np.load(WORK / f"{tag}.npz"))
        cat = np.load(VAL / "val-cat.npy") if tag == "val" else data["cat"]
        if tag != "fit":
            ii = np.sort(rng.choice(len(cat), 512, replace=False))
            xx = design(raw[ii], w)
            pred = np.array(
                [
                    xx[i].astype("f8") @ co[: xx.shape[1]] + co[xx.shape[1] + int(c)]
                    for i, c in enumerate(cat[ii])
                ]
            )
            err = np.max(
                abs(pred - np.load(WORK / f"{tag}-scores.npy", mmap_mode="r")[ii])
            )
            assert err < 2e-6
            check[tag] = {"checked_rows": len(ii), "max_abs": err}
            continue
        st = data["status"]
        sw = data["sham"]
        p = data["pos"]
        offset = data["offset"]
        size = np.diff(offset)
        assert (
            np.array_equal(st > 0, data["target"] > 0)
            and np.array_equal(sw > 0, st > 0)
            and np.all((st == 3) == (sw == 3))
        )
        edge = np.repeat(np.maximum.reduceat(p, offset[:-1]), size)
        edge = p == np.where(edge >= 30, edge, edge - 2)
        np.testing.assert_array_equal(edge, data["edge"])
        bins = np.where(
            edge,
            2,
            (p - np.repeat(np.minimum.reduceat(p, offset[:-1]), size) >= 10).astype(
                "i1"
            ),
        )
        for b in range(3):
            for c in (1, 2):
                np.testing.assert_array_equal(
                    np.add.reduceat(
                        ((st == c) & (bins == b)).astype("i4"), offset[:-1]
                    ),
                    np.add.reduceat(
                        ((sw == c) & (bins == b)).astype("i4"), offset[:-1]
                    ),
                )
        check[tag] = {
            "checked_all_positional_strata": True,
            "rows": len(st),
            "max_weight_sum_error": {},
        }
        for nm, vals in [
            ("normal", (st > 0).astype(float)),
            ("real", np.choose(st, [0.0, 2.0, 0.5, 1.0])),
            ("sham", np.choose(sw, [0.0, 2.0, 0.5, 1.0])),
        ]:
            wgt = vals / np.repeat(np.add.reduceat(vals, offset[:-1]), size)
            err = float(np.max(abs(np.add.reduceat(wgt, offset[:-1]) - 1)))
            assert err < 1e-14
            check[tag]["max_weight_sum_error"][nm] = err
        dim = len(w["mean"]) + 10 + w["projection"].shape[1]
        layout = [0, dim, dim + NCAT, dim + NCAT + NCELL]
        reg = np.r_[
            np.full(dim, RIDGE),
            np.full(NCAT, 0.002),
            np.full(NCELL, 0.0001),
            np.full(8, 0.0001),
        ]
        gradient = reg[:, None] * co.copy()
        max_s = np.maximum.reduceat(p, offset[:-1])
        edgecell = np.repeat(np.searchsorted([30, 51, 120], max_s) * 2, size) + edge
        obs = np.array([0.0, 2.0, 0.5, 1.0])[st]
        ctrl = np.array([0.0, 2.0, 0.5, 1.0])[sw]
        mixed = np.logical_or.reduceat(st == 1, offset[:-1]) & np.logical_or.reduceat(
            st == 2, offset[:-1]
        )
        ismix = np.repeat(mixed, size)
        ordinary = (st > 0).astype("f8")
        target = np.column_stack(
            [
                ordinary,
                obs,
                ctrl,
                np.where(ismix, obs, ordinary),
                np.where(ismix, ctrl, ordinary),
            ]
        )
        target /= np.repeat(np.add.reduceat(target, offset[:-1], axis=0), size, axis=0)
        for g in range(0, len(size), 256):
            hi = min(g + 256, len(size))
            group = slice(g, hi)
            rows = slice(offset[g], offset[hi])
            local = offset[g:hi] - offset[g]
            xx = design(raw[rows], w).astype("f8")
            indices = [
                layout[1] + cat[rows].astype("i4"),
                layout[2] + data["cell"][rows].astype("i4"),
                layout[3] + edgecell[rows].astype("i4"),
            ]
            score = xx @ co[:dim]
            for bins2 in indices:
                score += co[bins2]
            score -= np.repeat(
                np.maximum.reduceat(score, local, axis=0), size[group], axis=0
            )
            pr = np.exp(score)
            pr /= np.repeat(np.add.reduceat(pr, local, axis=0), size[group], axis=0)
            err = (pr - target[rows]) / len(size)
            gradient[:dim] += xx.T @ err
            for bins2 in indices:
                for arm in range(len(w["arms"])):
                    gradient[:, arm] += np.bincount(
                        bins2, weights=err[:, arm], minlength=len(co)
                    )
        check[tag]["cpu_raw_coordinate_gradient_inf"] = dict(
            zip(w["arms"].tolist(), np.max(abs(gradient), axis=0))
        )
        assert np.max(abs(gradient)) < 1e-6
    check["weights_sha256"] = sha(WORK / "weights.npz")
    dump("replay", check)


if __name__ == "__main__":
    run()

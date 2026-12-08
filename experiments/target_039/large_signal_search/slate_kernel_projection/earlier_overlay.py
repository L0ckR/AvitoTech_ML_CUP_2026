"""Forward replay with a chronological parent, calibration and held users."""

import numpy as np

from .evaluate import GRID, center, fit
from .long_comparison import new_pairs
from .stage import ARCHIVE, COMMON, CONDITIONAL, VAL, WORK, save
from ..metric_calibrated_training.long_release.earlier import predictions
from ..target_guided_updates.evaluate import assess, compare, official_scorer


def main():
    d = dict(np.load(ARCHIVE))
    r = predictions()
    f, i, y, off = (d[k] for k in ("f", "i", "y", "off"))
    for k in ("f", "i", "y"):
        np.testing.assert_array_equal(d[k], r[k])
    size = np.diff(off)
    train = r["fit"][off[:-1]]
    roster = r["test"][off[:-1]]
    with np.load(VAL) as cache:
        uid = cache["uid"]
        ts = cache["ts"]
        np.testing.assert_array_equal(cache["feed"], f[off[:-1]])
    cutoff = ts[d["cal"]].min()
    hold = roster & (ts >= cutoff)
    tune0 = roster & (ts < cutoff)
    known_hold = np.unique(uid[hold & (uid > 0)])
    tune = tune0 & ~np.isin(uid, known_hold)
    assert ts[train].max() < ts[tune].min() and ts[tune].max() < ts[hold].min()
    assert not np.any(np.isin(uid[train], known_hold))
    base = r["base"]
    long = base.copy()
    long[r["test"]] = r["scores"]["joint_real"]
    parent = {"direct": base, "long": long}
    # Search for pairs only in calibration and held feeds.
    oldpairs = np.load(WORK / "pairs.npy")
    mask = np.repeat(tune | hold, size)
    pairs = {}
    for name, score in parent.items():
        mixed = d["b"].copy()
        mixed[mask] = score[mask]
        pairs[name] = new_pairs(d, mixed, oldpairs)
    x = np.load(WORK / "val.npy", mmap_mode="r")
    dim = len(COMMON)
    width = len(CONDITIONAL)
    spec = dict(d, b=base, fit=train)
    common, _ = fit(x[:, :dim], spec)
    result = {}

    def rms(v):
        c = center(v.astype("f8"), off)
        return float(np.sqrt((np.add.reduceat(c * c, off[:-1]) / size)[train].mean()))

    for tag, v in (
        ("real", x[:, : dim + width]),
        ("sham", np.column_stack((x[:, :dim], x[:, dim + width :]))),
    ):
        z, _ = fit(v, spec)
        result[tag] = z - common
    factor = rms(base) / rms(result["real"])

    def trial(name, arm, alpha, feeds, verify):
        z = result[arm]
        b = parent[name]
        a, v = pairs[name].T
        m = np.repeat(feeds, size)
        diff = b[a] - b[v]
        hit = m[a] & (diff * (diff + alpha * factor * (z[a] - z[v])) < 0)
        kk, ll = a[hit], v[hit]
        scores = b.copy()
        scores[kk], scores[ll] = b[ll], b[kk]
        return assess(
            scores[m], f[m], i[m], y[m], official_scorer() if verify else None
        )

    cref = trial("direct", "real", 0, tune, True)["ndcg"]
    curves = {}
    for arm in result:
        curves[arm] = [
            float((trial("direct", arm, w, tune, False)["ndcg"] - cref).mean())
            for w in GRID
        ]
    chosen = GRID[int(np.argmax(curves["real"]))]
    ym = y[np.repeat(hold, size)]
    direct = trial("direct", "real", 0, hold, True)
    longref = trial("long", "real", 0, hold, True)
    recorded = {}
    for kind, w in (("calibrated", chosen), ("release_weight", 1 / 8)):
        entered = {
            name + "_" + arm: trial(name, arm, w, hold, True)
            for name in parent
            for arm in result
        }
        recorded[kind] = {
            k: {
                "ndcg": float(s["ndcg"].mean()),
                "vs_parent": compare(s, direct, ym),
                "vs_long": compare(s, longref, ym),
            }
            for k, s in entered.items()
        }
        recorded[kind]["real_vs_sham_on_long"] = compare(
            entered["long_real"], entered["long_sham"], ym
        )
        recorded[kind]["real_vs_sham_on_direct"] = compare(
            entered["direct_real"], entered["direct_sham"], ym
        )
    save(
        "earlier_overlay",
        dict(
            train=int(train.sum()),
            cal=int(tune.sum()),
            cal_before_uid_filter=int(tune0.sum()),
            held=int(hold.sum()),
            timeline=[
                [int(ts[m].min()), int(ts[m].max())] for m in (train, tune, hold)
            ],
            scale=factor,
            grid=GRID,
            calibration=curves,
            chosen=chosen,
            direct_ndcg=float(direct["ndcg"].mean()),
            long_ndcg=float(longref["ndcg"].mean()),
            long_vs_direct=compare(longref, direct, ym),
            outcomes=recorded,
        ),
    )
    print(
        "held",
        int(hold.sum()),
        "dose",
        chosen,
        "new-layer",
        recorded["calibrated"]["long_real"]["vs_long"]["delta"],
        flush=True,
    )


if __name__ == "__main__":
    main()

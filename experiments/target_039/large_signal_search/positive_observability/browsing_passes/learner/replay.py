"""Trace all chosen real/sham intervals and selected central negatives to the independent raw-transition bank."""

import numpy as np

from ..data.pairs import WORK as BANK
from .data import WORK, write


def key(feed, left, right):
    assert max(left.max(), right.max()) < 65536 and int(feed.max()) < 2**31
    return (feed.astype("i8") * 65536 + left) * 65536 + right


def main():
    d = dict(np.load(WORK / "roster.npz"))
    details = {}
    for j, arm in enumerate(["", "sham-"]):
        z = dict(np.load(BANK / (arm + "passes.npz")))
        k = key(z["feed"], z["left_slot"], z["right_slot"])
        order = np.argsort(k)
        slots = d["slots"][:, j]
        query = key(d["meta"][:, 2], slots[:, 0], slots[:, 2])
        ii = order[np.searchsorted(k[order], query)]
        np.testing.assert_array_equal(k[ii], query)
        assert (z["raw_adjacent"][ii] == 1).all()
        np.testing.assert_array_equal(z["left_position"][ii], d["pos"][:, j, 0])
        np.testing.assert_array_equal(z["right_position"][ii], d["pos"][:, j, 2])
        np.testing.assert_array_equal(z["uid"][ii], d["meta"][:, 3])
        np.testing.assert_array_equal(z["strict"][ii], d["meta"][:, 7])
        for row, n in enumerate(ii):
            a, b = z["offset"][n : n + 2]
            loc = np.flatnonzero(z["rows"][a:b] == slots[row, 1])
            assert len(loc) == 1 and z["recovery"][a + loc[0]] == 0
        details["real" if j == 0 else "sham"] = {
            "traced_triplets": len(ii),
            "exact_raw_adjacent": len(ii),
            "center_unique_and_unobserved": len(ii),
        }
    from .fit import BASE

    base = np.load(BASE.with_name("fit.npz"))["meta"]
    for subset, side in [("fit", 1), ("hold", 2)]:
        roster = d["meta"][d["meta"][:, 6] == side]
        inter = {
            "buyer_overlap": len(np.intersect1d(base[:, 3], roster[:, 3])),
            "feed_overlap": len(np.intersect1d(base[:, 4], roster[:, 2])),
        }
        if side == 2:
            assert max(inter.values()) == 0
        details["baseline_" + subset] = inter
    write("replay", details)


if __name__ == "__main__":
    main()

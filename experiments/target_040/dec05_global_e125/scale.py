"""Extend the measured 16k global source panels to nested, disjoint, matched 64k/96k draws."""

import numpy as np

from ..dec05_e125_packed.panel import digest, json_out
from ..fdx_pilot.train import write_array
from .train import ARMS, NATIVE, OUT, PANELS, source_ids


def allocate(count, capacity, total):
    """Target the measured 16k stratum histogram, capping strata with limited availability."""
    weights = count.astype("f8")
    if capacity[weights > 0].sum() < total:
        raise ValueError("Insufficient matched capacity")
    lo, hi = 0.0, float(total)
    for _ in range(60):
        scale = 0.5 * (lo + hi)
        if np.minimum(weights * scale, capacity).sum() < total:
            lo = scale
        else:
            hi = scale
    expected = np.minimum(weights * hi, capacity)
    result = np.floor(expected).astype("i8")
    left = int(total - result.sum())
    if left:
        eligible = np.flatnonzero(result < capacity)
        rank = eligible[np.argsort(-(expected - result)[eligible], kind="stable")]
        result[rank[:left]] += 1
    if result.sum() != total or np.any(result > capacity):
        raise ValueError("Rounding matched quotas")
    return result


def main():
    table, panels, metadata = source_ids()
    out = OUT / "scaling"
    out.mkdir(exist_ok=True)
    with np.load(NATIVE / "global-panel.npz") as packed:
        roster = packed["roster"]
        pilot = roster[packed["pilot"]]
        p = packed["prob"]
        allowed = {a: roster[packed[a]] for a in ARMS}
    sizes = table["M"].to_numpy()
    ts = table["timestamp"].to_numpy()
    key = sizes.astype("i8") // 8 * 32 + (ts - ts[roster].min()) // 43200
    nb = int(key[roster].max() + 1)
    bins = lambda idx: np.bincount(key[idx], minlength=nb)
    start = bins(panels["uniform"])
    np.testing.assert_array_equal(start, bins(panels["adapted"]))
    offset = np.load(PANELS / "offset-calibration-fidx.npy")
    blocked = np.unique(
        np.r_[
            panels["uniform"],
            panels["adapted"],
            np.intersect1d(*allowed.values()),
            offset,
        ]
    )
    pools = {a: np.setdiff1d(allowed[a], blocked) for a in ARMS}
    rng = np.random.default_rng(512812)
    for a in ARMS:
        ix = rng.permutation(pools[a])
        pools[a] = ix[np.argsort(key[ix], kind="stable")]
    counts = {a: bins(ix) for a, ix in pools.items()}
    capacity = np.minimum(*counts.values())
    used = np.zeros_like(capacity)
    rep = {
        "base": metadata,
        "seed": 512812,
        "matching": "8 candidates by half-day; start from 16,384 frozen rows; target the original 16k marginal histogram jointly with upper bounds on remaining strata. Matched arms are exclusive, additional rows exclude tree-offset calibration.",
        "stages": {},
    }
    for total in (65536, 98304):
        add = total - len(panels["uniform"])
        q = allocate(start, capacity - used, add)
        forarm = {}
        for a in ARMS:
            offsets = counts[a].cumsum() - counts[a]
            picks = np.concatenate(
                [
                    pools[a][offsets[k] + used[k] : offsets[k] + used[k] + q[k]]
                    for k in np.flatnonzero(q)
                ]
            )
            old = panels[a]
            panels[a] = ix = np.sort(np.r_[old, picks])
            if (
                len(np.unique(ix)) != total
                or not np.isin(old, ix).all()
                or np.isin(ix, offset).any()
            ):
                raise ValueError(f"{a} {total} source overlap or duplicate")
            write_array(out / f"{a}-{total}-fidx.npy", ix)
            forarm[a] = {
                "fidx_sha256": digest(ix),
                "feeds": len(ix),
                "candidates": int(sizes[ix].sum()),
                "candidate_exposures_per_epoch": int(sizes[ix].clip(max=128).sum()),
                "mean_random_probability": float(p[np.searchsorted(roster, ix)].mean()),
                "supervised_plus_policy_fit": len(np.union1d(ix, pilot)),
            }
        np.testing.assert_array_equal(bins(panels["uniform"]), bins(panels["adapted"]))
        if np.intersect1d(*panels.values()).size:
            raise ValueError("Scaled arms overlap")
        used += q
        union = np.unique(np.r_[pilot, panels["uniform"], panels["adapted"]])
        if len(union) * 5 >= len(table):
            raise ValueError("Global training budget")
        rep["stages"][str(total)] = {
            "arms": forarm,
            "supervised_union": 2 * total,
            "union_with_policy_fit": len(union),
            "union_with_policy_fit_and_tree_calibration": len(
                np.union1d(union, offset)
            ),
            "matched_nonempty_strata": int((bins(panels["uniform"]) > 0).sum()),
            "length_time_histogram_sha256": digest(bins(panels["uniform"])),
            "optimizer_steps_one_epoch": total // 64,
        }
    json_out(out / "scaling.json", rep)
    print(rep["stages"], flush=True)


if __name__ == "__main__":
    main()

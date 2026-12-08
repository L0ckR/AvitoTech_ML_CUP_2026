"""Separate donor-time drift and buyer context using a later held measurement of the same item."""

import numpy as np
import polars as pl
from .bank import HERE, WORK, WIT, KEEP, write
from ..choice_expert.evaluate import FIT_END, TUNE_END
from ..paired_response_transfer.run import pairs


def history():
    n = np.load(WORK / "counts.npy")
    t = np.load(WORK / "time.npy", mmap_mode="r")
    x = np.load(WORK / "obs.npy", mmap_mode="r")
    rng = np.random.default_rng(44178)
    ids = rng.choice(np.flatnonzero(n >= 8), 100000, replace=False)
    errors = np.zeros((3, 5))
    nrows = np.zeros(3, "i8")
    dist = np.zeros((3, 2))
    reps = np.zeros((3, 2), "i8")
    current_ties = np.zeros(3, "i8")
    same_tie = np.zeros(3, "i8")
    for k in ids:
        cut = min(n[k], KEEP)
        tt = t[k, :cut]
        xx = x[k, :cut]
        last = tt.argmax()
        earlier = tt < tt[last]
        for c, col in enumerate([0, 2, 4]):
            val = xx[last, col]
            good = earlier & np.isfinite(xx[:, col])
            old = xx[good, col]
            times = tt[good]
            if len(old) < 4 or not np.isfinite(val):
                continue
            same = xx[
                (tt == tt[last]) & (np.arange(cut) != last) & np.isfinite(xx[:, col]),
                col,
            ]
            same_tie[c] += np.sum(same == val)
            current_ties[c] += len(same)
            dt = (tt[last] - times) / 86400.0
            near = dt <= 0.25
            far = dt > 1
            for k2, m in enumerate((near, far)):
                dist[c, k2] += np.abs(old[m] - val).sum()
                reps[c, k2] += m.sum()
            context = 1 if col == 2 else 2
            gap = np.abs(xx[last, context] - xx[good, context])
            gap = np.nan_to_num(gap, nan=0.2)
            wt = np.exp2(-dt / 1.5)
            wc = np.exp(-gap / 0.1)
            mean = old.mean()
            # Ridge shrinkage and clipping avoid an unbounded single-item extrapolation.
            xt = (times.astype(float) - np.mean(times)) / 86400.0
            slope = (xt @ (old - mean)) / (xt @ xt + 1.0)
            future = (tt[last] - np.mean(times)) / 86400.0
            prediction = [
                mean,
                (wt @ old) / wt.sum(),
                mean + np.clip(slope * future, -0.2, 0.2),
                ((wt * wc) @ old) / (wt * wc).sum(),
                0,
            ]
            fake = wc[rng.permutation(len(old))] * wt
            prediction[-1] = (fake @ old) / fake.sum()
            errors[c] += (np.asarray(prediction) - val) ** 2
            nrows[c] += 1
    return {
        key: dict(
            held_items=int(nrows[j]),
            rmse={
                k: float(z)
                for k, z in zip(
                    [
                        "past_mean",
                        "time_kernel",
                        "time_extrapolation",
                        "time_and_buyer_context",
                        "permuted_context_same_item",
                    ],
                    np.sqrt(errors[j] / nrows[j]),
                )
            },
            mean_abs_earlier_gap_6h=float(dist[j, 0] / reps[j, 0]),
            mean_abs_earlier_gap_over_day=float(dist[j, 1] / reps[j, 1]),
            pair_changes_identical_rounded_timestamp=int(current_ties[j] - same_tie[j]),
            pairs_identical_rounded_timestamp=int(current_ties[j]),
        )
        for j, key in enumerate(["f1", "f3", "f5"])
    }


def main():
    dd = history()
    d = pl.read_parquet(WIT / "val/rows.parquet")
    f, i, y, t, cat = [
        d[k].to_numpy()
        for k in ("feed_id", "item_id", "target", "timestamp", "category_id")
    ]
    cc = np.load(WORK / "val-common.npy", mmap_mode="r")
    own = np.load(WORK / "val-true.npy", mmap_mode="r")
    swapped = np.load(WORK / "val-placebo.npy", mmap_mode="r")
    cov = cc[:, 13] >= np.log1p(4) - 1e-6
    result = {}
    for name, mask in [
        ("early", (t > FIT_END) & (t <= TUNE_END)),
        ("late", t > TUNE_END),
    ]:
        result[name] = dict(
            covered_rows=int((cov & mask).sum()),
            covered_positives=int((cov & mask & (y > 0)).sum()),
            positive_rows=int(np.sum(mask & (y > 0))),
        )
        winners, rivals, mass, _ = pairs(d, mask, 4419)
        for ch, k in enumerate(["f1", "f3", "f5"]):
            z = d[k].to_numpy()
            use = (
                (cat[winners] == cat[rivals])
                & cov[winners]
                & cov[rivals]
                & (abs(z[winners] - z[rivals]) < 0.075)
            )
            rr, ll = rivals[use], winners[use]
            uu = mass[use]

            def score(xx):
                a, b = xx[ll], xx[rr]
                valid = np.isfinite(a) & np.isfinite(b)
                return float(
                    np.average(
                        (a[valid] > b[valid]) + 0.5 * (a[valid] == b[valid]),
                        weights=uu[valid],
                    )
                )

            result[name][k] = dict(
                pairs=len(rr),
                feeds=int(np.unique(f[ll]).size),
                raw_accuracy=score(z),
                own_item_percentile_accuracy=score(own[:, 4 * ch]),
                matched_item_percentile_accuracy=score(swapped[:, 4 * ch]),
            )
    write(
        HERE / "audience-audit.json",
        dict(held_donor=dd, matched_pairs_same_category_near_equal_raw=result),
    )
    print(dd, result, flush=True)


if __name__ == "__main__":
    main()

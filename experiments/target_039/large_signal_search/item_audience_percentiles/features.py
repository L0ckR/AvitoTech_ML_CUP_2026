"""Build paired real and placebo percentiles and a shared item-level prior."""

import numpy as np
import polars as pl
from .bank import WORK, HERE, WIT, KEEP, FIELDS, lib, call, write
from ..paired_response_transfer.run import pairs
from ..choice_expert.evaluate import components
from ..witness_choice.learn import STATIC


def donor_summaries(query, n, t, obs):
    size = len(query)
    summary = np.full((size, 9), np.nan, "f4")
    between = np.zeros(3)
    within = np.zeros(3)
    grand_sum = np.zeros(3)
    grand_count = np.zeros(3)
    changes = np.zeros(3, "i8")
    good_count = np.zeros(3, "i8")
    pairs_dif = np.zeros(3)
    pairs_n = np.zeros(3)
    for lo in range(0, size, 8192):
        sl = slice(lo, min(lo + 8192, size))
        nn = n[sl]
        active = np.arange(KEEP) < np.minimum(nn, KEEP)[:, None]
        arr = obs[sl][:, :, [0, 2, 4]].astype("f8")
        active3 = active[:, :, None] & np.isfinite(arr)
        qq = active3.sum(1)
        arr[~active3] = 0
        ss = arr.sum(1)
        ssq = (arr * arr).sum(1)
        means = ss / qq.clip(1)
        var = (ssq / qq.clip(1) - means**2).clip(0)
        ok = qq >= 4
        grand_count += np.sum(qq * ok, axis=0)
        grand_sum += (ss * ok).sum(0)
        between += (qq * means**2 * ok).sum(0)
        within += (qq * var * ok).sum(0)
        good_count += ok.sum(0)
        changes += ((var > 1e-12) & ok).sum(0)
        # Use actual two different donor slots for an interpretable change rate.
        pair_ok = active3[:, 0] & active3[:, 1]
        pairs_n += pair_ok.sum(0)
        pairs_dif += ((arr[:, 0] != arr[:, 1]) & pair_ok).sum(0)
        means[qq == 0] = np.nan
        var[qq == 0] = np.nan
        latest = np.max(np.where(active, t[sl], 0), axis=1)
        earliest = np.min(np.where(active, t[sl], 2**31 - 1), axis=1)
        dates = np.where(nn > 0, latest, np.nan)
        summary[sl] = np.column_stack(
            (
                np.log1p(nn),
                means,
                np.sqrt(var),
                dates,
                np.where(nn > 0, (latest.astype("f8") - earliest) / 86400.0, np.nan),
            )
        )
    between -= grand_sum**2 / grand_count
    diag = {
        field: dict(
            items_with_4=int(good_count[k]),
            fraction_mutable_among_4=float(changes[k] / good_count[k]),
            historical_within_variance_fraction=float(
                within[k] / (between[k] + within[k])
            ),
            different_values_two_buyers=float(pairs_dif[k] / pairs_n[k]),
        )
        for k, field in enumerate(["f1", "f3", "f5"])
    }
    return summary, diag


def placebo(query, n, s):
    rng = np.random.default_rng(258831)
    known = np.flatnonzero(n > 0)
    x = s[known]
    bins = np.searchsorted([1, 2, 3, 5, 9, 17, 32, 63], n[known], side="left").astype(
        "i4"
    )
    date = (x[:, 7] // (2 * 86400)).astype("i4")
    cat = query["category_id"].to_numpy()[known].astype("i4")
    # Nearby empirical means inside category, coverage and recency strata.
    loc = (np.nan_to_num(x[:, 1:4], nan=0.5) * 31).astype("i4").clip(0, 31)
    morton = np.zeros(len(known), "i4")
    for k in range(5):
        for c in range(3):
            morton |= ((loc[:, c] >> k) & 1) << (3 * k + c)
    strata = ((cat * 16 + bins) * 65536 + date).astype("i8")
    o = np.lexsort((rng.random(len(known)), morton, strata))
    g = strata[o]
    st = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1]
    nstr = np.diff(np.r_[st, len(o)])
    local = np.arange(len(o)) - np.repeat(st, nstr)
    start = np.repeat(st, nstr)
    length = np.repeat(nstr, nstr)
    # Exchange adjacent items. An odd final block uses a three-cycle.
    dest = np.where(local % 2 == 0, local + 1, local - 1)
    odd = length % 2 == 1
    dest = np.where(
        odd & (local >= length - 3),
        np.where(local == length - 1, length - 3, local + 1),
        dest,
    )
    dest = np.where(length == 1, local, dest)
    per = np.full(len(n), -1, "i4")
    a = known[o]
    b = known[o[start + dest]]
    assert np.array_equal(np.sort(a), np.sort(b)) and np.all(
        query["category_id"].to_numpy()[a] == query["category_id"].to_numpy()[b]
    )
    per[a] = b
    per[a[a == b]] = -1
    use = a != b
    diag = dict(
        covered=len(known),
        fraction_changed=float(use.mean()),
        median_abs_mean_difference=np.nanmedian(
            np.abs(s[a[use], 1:4] - s[b[use], 1:4]), axis=0
        ).tolist(),
        median_abs_donor_count_difference=float(np.median(abs(n[a[use]] - n[b[use]]))),
    )
    return per, diag


def main():
    query = pl.read_parquet(WORK / "query.parquet")
    qitems = query["item_id"].to_numpy()
    n = np.load(WORK / "counts.npy")
    t = np.load(WORK / "time.npy", mmap_mode="r")
    obs = np.load(WORK / "obs.npy", mmap_mode="r")
    native = lib()
    common, variance = donor_summaries(query, n, t, obs)
    per, matches = placebo(query, n, common)
    np.save(WORK / "summary.npy", common)
    np.save(WORK / "placebo.npy", per)
    report = {}
    for split in ["production", "val"]:
        d = pl.read_parquet(WIT / split / "rows.parquet")
        f, tm = d["feed_id"].to_numpy(), d["timestamp"].to_numpy()
        st, sz = components(f)
        meta = {}
        if split == "production":
            cutoff = np.sort(tm[st])[2 * len(st) // 3]
            train = pairs(d, tm < cutoff, 5531)
            held = pairs(d, tm >= cutoff, 7753)
            selected = np.unique(np.concatenate([*train[:2], *held[:2]]))
            d = d[selected]
            save = {}
            for k, p in [("train", train), ("held", held)]:
                for label, val in zip(("win", "lose", "mass"), p[:3]):
                    save[f"{k}_{label}"] = (
                        np.searchsorted(selected, val).astype("i4")
                        if label != "mass"
                        else val.astype("f4")
                    )
            np.savez(WORK / "pairs.npz", **save)
            meta = dict(
                training_feeds=int((tm[st] < cutoff).sum()),
                held_feeds=int((tm[st] >= cutoff).sum()),
                cutoff=int(cutoff),
                training_pairs=len(train[0]),
                held_pairs=len(held[0]),
            )
        df = d.select("feed_id", "item_id", "category_id", "target", "timestamp")
        df.write_parquet(WORK / f"{split}-keys.parquet")
        tm = d["timestamp"].to_numpy()
        item = d["item_id"].to_numpy()
        ix = np.searchsorted(qitems, item).clip(0, len(n) - 1).astype("i4")
        found = qitems[ix] == item
        assert np.all(found | (item <= 0))
        prior = common[ix].copy()
        prior[~found] = np.nan
        prior[:, 7] = (tm.astype("f8") - prior[:, 7]) / 86400.0
        full = np.column_stack((d.select(STATIC).to_numpy(), prior)).astype("f4")
        np.save(WORK / f"{split}-common.npy", full)
        # The time difference uses exactly representable int32 values originally rounded to 128s.
        raw = np.ascontiguousarray(d.select(FIELDS).to_numpy(), dtype="f4")
        actual = np.where(found & (n[ix] > 0) & (per[ix] >= 0), ix, -1).astype("i4")
        sham = np.where(actual >= 0, per[ix], -1).astype("i4")
        for name, slots in [("true", actual), ("placebo", sham)]:
            out = np.empty((len(slots), 14), "f4")
            call(native.derive, slots, tm, raw, n, t, obs, out)
            np.save(WORK / f"{split}-{name}.npy", out)
        eligible = actual >= 0
        covered = eligible & (n[ix] >= 4)
        y = d["target"].to_numpy() > 0
        report[split] = dict(
            rows=len(d),
            all_cov=float(eligible.mean()),
            four_cov=float(covered.mean()),
            positive_four_cov=float(covered[y].mean()),
            **meta,
        )
        print(split, report[split], flush=True)
    write(
        HERE / "features.json",
        dict(within_item=variance, placebo=matches, queries=report),
    )


if __name__ == "__main__":
    main()

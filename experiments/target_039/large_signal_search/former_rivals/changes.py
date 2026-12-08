"""Compare each focal ID with itself before and after a former winner's loss of recorded offers."""

import json
import numpy as np
import polars as pl
from .build import HERE, WORK, SOURCE, EPOCH


def main():
    ids = np.load(WORK / "ids.npy")
    cnt = np.load(WORK / "count.npy", mmap_mode="r")
    volume = np.load(WORK / "volume.npy")
    p = pl.read_parquet(WORK / "pairs.parquet").filter(pl.col("day") <= 3)
    focal = np.unique(p["loser"].to_numpy())
    ng = len(focal)
    compact = np.full(ids[-1] + 1, -1, "i4")
    compact[focal] = np.arange(ng, dtype="i4")
    lo = compact[p["loser"].to_numpy()]
    wi = np.searchsorted(ids, p["winner"].to_numpy())
    cat = np.zeros(ng, "i4")
    cat[lo] = p["category_id"].to_numpy()
    graph = np.unique(lo.astype("u8") * len(ids) + wi.astype("u8"))
    lo = (graph // len(ids)).astype("i4")
    wi = (graph % len(ids)).astype("i4")
    # Pair discovery finishes before the before-period response is read.
    pre = cnt[:, 4:6].sum(1)
    mid = cnt[:, 6:9].sum(1)
    ratio = float(volume[6:9].sum() / volume[4:6].sum())
    ok = pre[wi] >= 2
    lo, wi = lo[ok], wi[ok]
    num = np.bincount(lo, minlength=ng)
    gone = np.bincount(lo, weights=mid[wi] == 0, minlength=ng)
    total = np.bincount(lo, weights=pre[wi], minlength=ng)
    current = np.searchsorted(ids, focal)
    categories = np.zeros((2, 128 * 64), "i8")
    positives = np.zeros_like(categories)
    exposures = np.zeros((ng, 2), "i4")
    actual = np.zeros((ng, 2), "i4")
    expected = np.zeros((ng, 2), "f4")
    roster = pl.read_parquet(SOURCE / "roster.parquet").sort("doc")
    day = roster["timestamp"].to_numpy() // 86400 - EPOCH
    window = np.full(len(day), -1, "i1")
    window[(day >= 4) & (day <= 5)] = 0
    window[(day >= 12) & (day <= 14)] = 1

    def rows():
        for file in sorted((SOURCE / "parts").glob("*.parquet")):
            frame = pl.read_parquet(
                file, columns=["doc", "item_id", "category_id", "pos", "target"]
            )
            phase = window[frame["doc"].to_numpy()]
            frame = frame.filter(pl.Series(phase >= 0))
            phase = phase[phase >= 0]
            code = (
                frame["category_id"].to_numpy().astype("i4") * 64
                + frame["pos"].to_numpy()
            )
            it = frame["item_id"].to_numpy()
            y = frame["target"].to_numpy()
            yield phase, code, it, y

    for phase, code, it, y in rows():
        k = phase.astype("i4") * 8192 + code
        categories += np.bincount(k, minlength=16384).reshape(2, -1)
        positives += (
            np.bincount(k, weights=y, minlength=16384).astype("i8").reshape(2, -1)
        )
    prob = (positives + 40 * positives.sum(1)[:, None] / categories.sum(1)[:, None]) / (
        categories + 40
    )
    for phase, code, it, y in rows():
        good = it < len(compact)
        r = compact[it[good]]
        subset = r >= 0
        which = r[subset]
        h = phase[good][subset]
        true = y[good][subset]
        exp = prob[h, code[good][subset]]
        np.add.at(exposures, (which, h), 1)
        np.add.at(actual, (which, h), true)
        np.add.at(expected, (which, h), exp)

    def cohort(minimum):
        eligible = (num >= 1) & (exposures.min(1) >= minimum) & (mid[current] > 0)
        treated = gone >= 1
        # Factorize identical before-window strata. Outcomes are absent from the matching variables.
        group = cat * 8 + np.digitize(pre[current], [2, 4, 8, 16, 32, 64, 128])
        group = group * 5 + np.digitize(num, [2, 3, 5, 8])
        group = group * 6 + np.digitize(total / num.clip(1), [3, 5, 9, 16, 32])
        harm = np.bincount(group[eligible & treated], minlength=group.max() + 1)
        remain = np.bincount(group[eligible & ~treated], minlength=len(harm))
        matched = eligible & (harm[group] > 0) & (remain[group] > 0)
        residual = (actual - expected) / exposures.clip(1)
        delta = residual[:, 1] - residual[:, 0]
        ctr = actual / exposures.clip(1)
        out = {}
        # Equal weight per treated focal ID. Give comparators corresponding total weight in each stratum.
        for name, t in [
            ("former_winner_missing", True),
            ("every_former_winner_observed", False),
        ]:
            keep = matched & (treated == t)
            ids = np.flatnonzero(keep)
            w = np.ones(len(ids)) if t else harm[group[ids]] / remain[group[ids]]
            avg = lambda z: float(np.average(z[ids], weights=w))
            out[name] = dict(
                ids=len(ids),
                unique_strata=int(np.unique(group[ids]).size),
                pre_offers=int(exposures[ids, 0].sum()),
                post_offers=int(exposures[ids, 1].sum()),
                pre_actions=int(actual[ids, 0].sum()),
                post_actions=int(actual[ids, 1].sum()),
                pre_rate=avg(ctr[:, 0]),
                post_rate=avg(ctr[:, 1]),
                mean_within_id_adjusted_change=avg(delta),
            )
        a = out["former_winner_missing"]
        b = out["every_former_winner_observed"]
        out["difference_in_adjusted_changes"] = (
            a["mean_within_id_adjusted_change"] - b["mean_within_id_adjusted_change"]
        )
        return out

    report = dict(
        market_volume_ratio=ratio,
        earlier_unique_rival_pairs=len(graph),
        before_days=[4, 5],
        transition_days=[6, 7, 8],
        after_days=[12, 13, 14],
        any_repeat=cohort(1),
        at_least_two_each_side=cohort(2),
    )
    (HERE / "same-id.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    main()

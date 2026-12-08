"""Candidate features for true missing history entries with independent donor support."""

from pathlib import Path

import numpy as np

from ..fit import unit
from ..stage import WORK, VAL, official, save
from ....market.graph import embeddings

HERE = Path(__file__).resolve().parent
DIRECT = WORK / "direct"
GENERAL = (
    "has_missing_support",
    "log_support_events",
    "first_support_recency",
    "log_median_donors",
    "any_observed_history",
    "log_observed_events",
    "first_observed_recency",
    "observed_max",
    "observed_top3_mean",
    "observed_recency_mean",
    "observed_recency_max",
    "center_max",
    "center_top3_mean",
    "center_recency_mean",
    "center_recency_max",
)
INCREMENT = (
    "max_minus_center",
    "top3_minus_center",
    "recency_mean_minus_center",
    "recency_max_minus_center",
    "positive_margin_over_known_minus_center",
    "recency_margin_over_known_minus_center",
)


def geometry(candidates, history, depth):
    scores = candidates @ history.T
    weight = np.exp2(-depth.astype("f4") / 32)
    top3 = np.partition(scores, -min(3, scores.shape[1]), axis=1)[:, -min(3, scores.shape[1]) :]
    return np.column_stack(
        (scores.max(1), top3.mean(1), scores @ weight / weight.sum(), (scores * weight).max(1))
    )


def build(split="val", source_only=False):
    assert split == "val"
    target = WORK / "direct-strict" if source_only else DIRECT
    target.mkdir(exist_ok=True)
    data = official(VAL)
    path = (WORK / "strict" if source_only else WORK) / split
    bank = embeddings(VAL.parent)
    ids, support = (np.load(path / (x + ".npy")) for x in ["items", "n_donors"])
    real, sham, center = (unit(np.load(path / (x + ".npy"))) for x in ["real", "sham", "center"])
    nrows = data["item_id"].list.len().sum()
    g = np.zeros((nrows, len(GENERAL)), "f4")
    specific = {k: np.zeros((nrows, len(INCREMENT)), "f4") for k in ["real", "sham"]}
    keys = np.zeros((nrows, 3), "i4")
    start = 0
    for feed, _, _, items, idx, cats, hids, hcat, _, _, hidx in data.iter_rows():
        idx = np.asarray(idx, "i4")
        items = np.asarray(items, "i4")
        cats = np.asarray(cats, "i4")
        order = np.argsort(items, kind="stable")
        items, idx, cats = items[order], idx[order], cats[order]
        num = len(items)
        keys[start : start + num] = np.column_stack((np.repeat(feed, num), items, cats))
        hids, hcat, hidx = (np.asarray(x, "i4") for x in (hids, hcat, hidx))
        where = np.searchsorted(ids, hids)
        filled = (where < len(ids)) & (ids[np.minimum(where, len(ids) - 1)] == hids)
        assert not np.any(filled & (hidx >= 0))
        for cat in np.unique(hcat[filled]):
            offered = np.flatnonzero((cats == cat) & (idx >= 0))
            if not len(offered):
                continue
            missing = np.flatnonzero(filled & (hcat == cat))
            known = np.flatnonzero((hcat == cat) & (hidx >= 0))
            src = where[missing]
            v = unit(bank[idx[offered]])
            row = offered + start
            ordinary = (
                geometry(v, unit(bank[hidx[known]]), known) if len(known) else np.zeros((len(row), 4), "f4")
            )
            c = geometry(v, center[src], missing)
            g[row, :7] = [
                1,
                np.log1p(len(missing)),
                np.exp2(-missing[0] / 32),
                np.log1p(np.median(support[src])),
                bool(len(known)),
                np.log1p(len(known)),
                np.exp2(-known[0] / 32) if len(known) else 0,
            ]
            g[row, 7:11] = ordinary
            g[row, 11:] = c
            for k, table in [("real", real), ("sham", sham)]:
                val = geometry(v, table[src], missing)
                specific[k][row, :4] = val - c
                baseline = ordinary[:, [0, 3]] if len(known) else np.full((len(row), 2), -1, "f4")
                specific[k][row, 4:] = np.maximum(val[:, [0, 3]] - baseline, 0) - np.maximum(
                    c[:, [0, 3]] - baseline, 0
                )
        start += num
    assert nrows == start
    for k, v in [("keys", keys), ("ordinary", g), *specific.items()]:
        assert np.isfinite(v).all()
        tmp = target / (k + ".partial.npy")
        np.save(tmp, v)
        tmp.replace(target / (k + ".npy"))
    save(
        HERE / ("strict-features.json" if source_only else "features.json"),
        dict(
            rows=nrows,
            feeds=len(data),
            supported_rows=int(np.count_nonzero(g[:, 0])),
            supported_feeds=int(len(np.unique(keys[g[:, 0] > 0, 0]))),
            general_features=GENERAL,
            specific_features=INCREMENT,
        ),
    )
    print("STAGED", nrows, int(g[:, 0].sum()), flush=True)


if __name__ == "__main__":
    build()

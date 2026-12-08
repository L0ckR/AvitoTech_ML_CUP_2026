"""Choose production examples excluded from the three trained native source panels."""

import json
import numpy as np
import polars as pl
from ..dec04_ensemble.mixer import HOST
from ..dec04_signal.competition import FLAT

OUT = HOST / "dec05_source_witness"
NATIVE = HOST / "dec04_native"
BASIC = NATIVE / "exam-adapted"
RICH = NATIVE / "panel-density160/covis/exam-adapted"
MODELS = {
    "native_early": (BASIC, "early"),
    "native_swa": (BASIC, "swa"),
    "rich_early": (RICH, "early"),
    "rich_swa": (RICH, "swa"),
    "rich_mean2345": (RICH, "average_2345"),
}
EDGES = [8, 16, 30, 50, 80, 120, 180, 240]


def quotas(capacity, target, total):
    allocation = np.minimum((total * target / target.sum()).astype(int), capacity)
    while allocation.sum() < total:
        allow = allocation < capacity
        fill = np.where(allow, target / (allocation + 1), -1)
        allocation[np.argmax(fill)] += 1
    return allocation


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    a = np.load(NATIVE / "panel-context-gaps.npz")
    d = np.load(NATIVE / "panel-density160.npz")
    p = a["prob"]
    roster = a["roster"]
    np.testing.assert_array_equal(roster, d["roster"])
    np.testing.assert_allclose(p, d["prob"], equal_nan=True)
    src = pl.read_parquet(FLAT / "train/feeds.parquet")[roster]
    u = src["user_id"].to_numpy()
    t = src["timestamp"].to_numpy()
    m = src["M"].to_numpy()
    evs = [pl.read_parquet(FLAT / s / "feeds.parquet") for s in ("val", "test")]
    eval_us = np.concatenate([f["user_id"].to_numpy() for f in evs])
    members = np.unique(np.r_[a["adapted"], a["uniform"], d["adapted"]])
    other = np.r_[u[members], eval_us]
    valid = ~np.isin(u, other[other > 0])
    valid[members] = False
    eligible = np.flatnonzero(valid & (p >= 0.5))
    high = int(np.sum(valid & (p >= 0.8)))
    uid = u[eligible]
    group = np.where(uid > 0, uid, -1 - roster[eligible])
    _, first = np.unique(group, return_index=True)
    elig = np.sort(eligible[first])
    bins = np.digitize(m, EDGES)
    test_hist = np.bincount(
        np.digitize(evs[1]["M"].to_numpy(), EDGES), minlength=len(EDGES) + 1
    )
    rng = np.random.default_rng(20261205)
    boundaries = np.quantile(t[elig], [0.55, 0.77])
    wave = np.digitize(t, boundaries)
    counts = [5632, 2048, 2560]
    parts = []
    summary = []
    for i, tot in enumerate(counts):
        pool = elig[wave[elig] == i]
        capacity = np.bincount(bins[pool], minlength=len(test_hist))
        need = quotas(capacity, test_hist, tot)
        chosen = []
        for b, k in enumerate(need):
            v = pool[bins[pool] == b]
            w = p[v].astype("f8") ** 3
            chosen.extend(
                rng.choice(v, int(k), replace=False, p=w / w.sum()) if k else []
            )
        ix = np.sort(chosen)
        parts.append(ix)
        summary.append(
            dict(
                feeds=len(ix),
                rows=int(m[ix].sum()),
                above_08=int((p[ix] >= 0.8).sum()),
                mean_p=float(p[ix].mean()),
                length_histogram=need.tolist(),
                time=[int(t[ix].min()), int(t[ix].max())],
            )
        )
    sel = np.concatenate(parts)
    assert np.all(np.diff(roster[sel]) > 0) and not np.isin(sel, members).any()
    gids = np.where(u[sel] > 0, u[sel], -1 - roster[sel])
    assert len(gids) == len(np.unique(gids))
    assert not np.isin(u[sel], other[other > 0]).any()
    absolute = roster[sel]
    np.savez(
        OUT / "roster.npz",
        fidx=absolute,
        partition=np.repeat(np.arange(3), counts),
        prob=p[sel],
    )
    r = dict(
        common=len(roster),
        excluded_panel_union=len(members),
        three_panels=[
            "panel-context-gaps/adapted",
            "panel-context-gaps/uniform",
            "panel-density160/adapted",
        ],
        prob_ge_05=len(eligible),
        prob_ge_08=high,
        known_buyers_deduplicated=len(eligible) - len(elig),
        split_counts=summary,
        test_length_histogram=test_hist.tolist(),
        length_edges=EDGES,
        rows=int(m[sel].sum()),
        known_eval_or_training_buyer_overlap=0,
    )
    (OUT / "roster.json").write_text(json.dumps(r, indent=2) + "\n")
    print(r, flush=True)


if __name__ == "__main__":
    main()

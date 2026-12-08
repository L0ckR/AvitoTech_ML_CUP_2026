"""Verify and score fixed long-feed arm replacements against the published ensemble."""

import json
import numpy as np
import polars as pl

from ..order_selected_r02.evaluate import frozen_context, order, mapped, comb
from ..order_selected_r02.data import canonical, write, digest
from ..choice_expert.evaluate import (
    components,
    official_scorer,
    ranked_metrics,
    transfer,
    TUNE_END,
    BINS,
)
from .run import WORK, HERE, SEEDS, KEYS


def evaluate():
    raw, context = frozen_context(WORK / "keys.parquet")
    f, i, b, anchor, personal, w, old, recent, cw, arc = context
    _, sz = components(f)
    long_rows = np.repeat(sz >= 120, sz)
    assert (
        pl.read_parquet(canonical.OUT / "keys.parquet")
        .cast(raw.select(KEYS).schema)
        .equals(raw.select(KEYS))
    )
    distribution = np.mean([arc[s].astype("f8") for s in [666, 42, 2026]], axis=0)
    predecessor = {
        s: np.load(canonical.OUT / f"selected-{s}.npz")["rank"] for s in [42, 666, 2026]
    }
    ref = mapped(f, i, order(f, i, list(predecessor.values())), distribution)
    np.testing.assert_allclose(ref[long_rows], anchor[long_rows], rtol=0, atol=3e-13)

    def as_release(diff):
        return comb(
            anchor + np.where(long_rows, diff, 0), personal, w, f, old, recent, cw
        )

    models = {"incumbent": b}
    np.testing.assert_array_equal(as_release(0.0), b)
    for stage in ["before", "after"]:
        for active in [SEEDS, (42,), (666,)]:
            maps = {}
            suffix = "" if len(active) == 2 else f"_{active[0]}"
            for arm in ["small", "large"]:
                branches = [
                    np.load(WORK / f"{stage}-{arm}-{s}.npy")
                    if s in active
                    else predecessor[s]
                    for s in [42, 666, 2026]
                ]
                assert all(np.isfinite(arr).all() for arr in branches)
                rank = order(f, i, branches)
                maps[arm] = mapped(f, i, rank, distribution)
                models[stage + "_" + arm + suffix] = as_release(maps[arm] - ref)
            models[stage + "_increment" + suffix] = as_release(
                maps["large"] - maps["small"]
            )
    assert all(
        np.array_equal(arr[~long_rows], b[~long_rows]) for arr in models.values()
    )
    y, tt = raw["target"].to_numpy(), raw["timestamp"].to_numpy()
    bins = json.loads(BINS.read_text())["bins"]
    judge = official_scorer()
    res = {}
    for wave, mask in [("early", tt <= TUNE_END), ("late", tt > TUNE_END)]:
        ff, ii, yy = f[mask], i[mask], y[mask]
        _, n = components(ff)
        eligible = n >= 120
        vals = {}
        for name, arr in models.items():
            sc = arr[mask]
            nd, top = ranked_metrics(sc, ff, ii, yy)
            off = judge(pl.DataFrame(dict(feed_id=ff, target=yy, score=sc)))
            np.testing.assert_allclose(nd.mean(), off["ndcg"], rtol=0, atol=1e-12)
            vals[name] = nd, yy[top]

        def contrast(left, right):
            a, at = vals[left]
            r, rt = vals[right]
            dif = a - r
            assert not np.any(dif[~eligible])
            return dict(
                delta=float(dif.mean()),
                delta_long=float(dif[eligible].mean()),
                delta_public_length_mix=transfer(dif, n, bins),
                ndcg=float(a.mean()),
                long_ndcg=float(a[eligible].mean()),
                top1_fixed=int(((at > 0) & (rt == 0)).sum()),
                top1_lost=int(((at == 0) & (rt > 0)).sum()),
                oracle_max_two_delta=float(np.maximum(dif, 0).mean()),
            )

        cards = {k: contrast(k, "incumbent") for k in vals}
        direct = {}
        for stage in ["before", "after"]:
            for suff in ["", "_42", "_666"]:
                direct[stage + suff] = contrast(
                    stage + "_large" + suff, stage + "_small" + suff
                )
        nd0 = vals["incumbent"][0]
        omniscient = (
            np.maximum.reduce([nd0, vals["after_large"][0], vals["after_small"][0]])
            - nd0
        )
        oracle_increment = np.maximum(omniscient, vals["after_increment"][0] - nd0)
        res[wave] = dict(
            feeds=len(n),
            long_feeds=int(eligible.sum()),
            candidate_rows=len(ff),
            models=cards,
            large_over_small=direct,
            per_feed_oracle_max_three_delta=float(omniscient.mean()),
            public_length_mix_oracle=transfer(omniscient, n, bins),
            per_feed_oracle_including_increment_delta=float(oracle_increment.mean()),
            public_length_mix_oracle_including_increment=transfer(
                oracle_increment, n, bins
            ),
        )
    res["key_sha256"] = digest(WORK / "keys.parquet")
    write(HERE / "results.json", res)
    for wave in ["early", "late"]:
        print(
            wave,
            res[wave]["large_over_small"]["after"],
            res[wave]["models"]["after_large"],
            flush=True,
        )


if __name__ == "__main__":
    evaluate()

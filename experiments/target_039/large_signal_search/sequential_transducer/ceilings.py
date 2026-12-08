"""Exact hindsight ceilings of the already-calibrated four-way, whole-feed decisions."""

import argparse
import json
import numpy as np
import polars as pl

from .evaluate import (
    ARMS,
    HERE,
    PRED,
    components,
    digest,
    inputs,
    merge,
    per_feed_ndcg,
    official_scorer,
    FIT_END,
    TUNE_END,
)


def calculate(shards, seed):
    evidence_file = HERE / f"evaluation-{shards}-adapt-{seed}.json"
    previous = json.loads(evidence_file.read_text())
    assert (
        set(previous["arms"]) == set(ARMS)
        and previous["stage"] == "adapt"
        and previous["seeds"] == [seed]
    )
    d, _ = inputs()
    mask = d["t"] > FIT_END
    f, i, t, y, b = (d[k][mask] for k in ("f", "i", "t", "y", "b"))
    st, sz = components(f)
    native = {}
    blend = {}
    source = PRED if shards == 512 else PRED / str(shards)
    full_keys = pl.DataFrame(dict(feed_id=d["f"], item_id=d["i"], target=d["y"]))
    for arm in ARMS:
        path = source / f"{arm}-{seed}-adapt.parquet"
        meta = previous["source"][f"{arm}-{seed}"]
        assert digest(path) == meta["sha256"]
        sc = pl.read_parquet(path)
        assert (
            sc.select("feed_id", "item_id", "target")
            .cast(full_keys.schema)
            .equals(full_keys)
        )
        s = sc["score"].to_numpy()[mask].astype("f4")
        v = s.astype("f8")
        scale = meta["calibration_within_slate_scale"]
        weight = previous["calibration"][arm]["weight"]
        delta = (v - np.repeat(np.add.reduceat(v, st) / sz, sz)) / max(scale, 1e-8)
        native[arm] = s
        blend[arm] = merge(b, delta, weight)
    out = {
        "source_evaluation_sha256": digest(evidence_file),
        "weights": {a: previous["calibration"][a]["weight"] for a in ARMS},
        "waves": {},
    }
    judge = official_scorer()
    for wave, rows in [("early", t <= TUNE_END), ("late", t > TUNE_END)]:
        ff, yy, bb = f[rows], y[rows], b[rows]
        _, length = components(ff)
        ref = per_feed_ndcg(ff, yy, bb)[1]
        expected = previous["waves"][wave]["all"]["comparisons"]
        np.testing.assert_allclose(
            ref.mean(),
            expected["hstu_blend_vs_base"]["reference_ndcg"],
            atol=1e-12,
            rtol=0,
        )
        rep = {"feeds": len(length), "base_ndcg": float(ref.mean())}
        for phase, models in [("blend", blend), ("standalone", native)]:
            nums = [ref]
            pred = [bb]
            for a in ARMS:
                q = models[a][rows]
                nd = per_feed_ndcg(ff, yy, q)[1]
                tag = "blend" if phase == "blend" else "native"
                np.testing.assert_allclose(
                    nd.mean(),
                    expected[f"{a}_{tag}_vs_base"]["ndcg"],
                    atol=1e-12,
                    rtol=0,
                )
                nums.append(nd)
                pred.append(q)
            curves = np.stack(nums)
            take = curves.argmax(axis=0)
            chosen = np.repeat(take, length)
            best = bb.copy()
            for j, s in enumerate(pred):
                best[chosen == j] = s[chosen == j]
            oracle = curves.max(axis=0)
            actual = judge(pl.DataFrame(dict(feed_id=ff, target=yy, score=best)))[
                "ndcg"
            ]
            np.testing.assert_allclose(actual, oracle.mean(), atol=1e-12, rtol=0)
            rep[phase] = dict(
                oracle_ndcg=float(actual),
                oracle_delta=float((oracle - ref).mean()),
                improvable_feeds=int((oracle > ref + 1e-12).sum()),
                best_single_released_delta=float(
                    max(nd.mean() for nd in nums[1:]) - ref.mean()
                ),
                individual_fixed_deltas={
                    a: float((v - ref).mean()) for a, v in zip(ARMS, nums[1:])
                },
            )
        out["waves"][wave] = rep
    dest = HERE / f"oracle-{shards}-adapt-{seed}.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    for w, r in out["waves"].items():
        print(
            w,
            r["base_ndcg"],
            r["blend"]["oracle_delta"],
            r["standalone"]["oracle_delta"],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shards", required=True, type=int)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    calculate(a.shards, a.seed)

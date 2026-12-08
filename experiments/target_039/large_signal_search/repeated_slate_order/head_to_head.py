"""Compare the directly observed precedence of exactly the same listing pair on subsequent buyers."""

import json
import numpy as np
import polars as pl
from .stage import HERE, WORK, SHARED
from ..choice_expert.evaluate import FIT_END, TUNE_END


def main():
    q = pl.read_parquet(
        WORK / "query.parquet",
        columns=[
            "q",
            "split",
            "timestamp",
            "item_id",
            "category_id",
            "priority",
            "feed_id",
        ],
    )
    targets = (
        pl.read_parquet(SHARED / "query.parquet")
        .with_columns(
            pl.when(pl.col("wave") == "h")
            .then(pl.lit("held"))
            .otherwise(pl.lit("val"))
            .alias("split")
        )
        .select("split", "feed_id", "item_id", "target")
        .unique(["split", "feed_id", "item_id"])
    )
    lab = q.select("split", "feed_id", "item_id").join(
        targets,
        on=["split", "feed_id", "item_id"],
        how="left",
        maintain_order="left",
        validate="1:1",
    )["target"]
    assert not lab.null_count()
    y = lab.to_numpy().astype("f4")
    pri = q["priority"].to_numpy()
    ts = q["timestamp"].to_numpy()
    train = q["split"].to_numpy() == "held"
    cats = q["category_id"].to_numpy()
    idq = q["q"].to_numpy()
    cut = json.loads((HERE / "results.json").read_text())["source_boundary"]
    typ = np.dtype(
        [(k, "i4") for k in ["a", "b", "n"]]
        + [(k, "f4") for k in ["true", "sham", "usual"]]
    )
    pair = np.fromfile(WORK / "pairs.bin", dtype=typ)
    a, b = pair["a"], pair["b"]
    assert np.array_equal(idq[a], idq[b])
    direct = {k: pair[k] for k in ("true", "sham", "usual")}
    pred = np.load(WORK / "prior.npy")
    baseline = pred[:, 0] + pred[:, 1]
    direct["current_own"] = baseline[a] - baseline[b]

    def calc(y, mask):
        ok = mask & (y != 0)
        ff = idq[a[ok]]
        feed, inv, counts = np.unique(ff, return_inverse=True, return_counts=True)
        report = dict(pairs=int(ok.sum()), feeds=len(feed), acc={})
        for k, z in direct.items():
            hit = (y[ok] * z[ok] > 0) + 0.5 * (z[ok] == 0)
            report["acc"][k] = (
                float(np.average(hit, weights=1 / counts[inv])) if len(hit) else None
            )
        return report

    out = {}
    for wave, mask in [
        ("held", train[a] & (ts[a] > cut)),
        ("early", ~train[a] & (ts[a] > FIT_END) & (ts[a] <= TUNE_END)),
        ("late", ~train[a] & (ts[a] > TUNE_END)),
    ]:
        out[wave] = {}
        for name, selection in [
            ("all", mask),
            ("same_category", mask & (cats[a] == cats[b])),
            ("same_category_repeat", mask & (cats[a] == cats[b]) & (pair["n"] >= 2)),
            (
                "same_category_consistent",
                mask
                & (cats[a] == cats[b])
                & (pair["n"] >= 2)
                & (np.abs(pair["true"]) == pair["n"]),
            ),
        ]:
            entry = {"actions": calc(y[a] - y[b], selection)}
            if wave == "held":
                entry["order"] = calc(pri[a] - pri[b], selection)
            out[wave][name] = entry
    (HERE / "head-to-head.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    print(out)


if __name__ == "__main__":
    main()

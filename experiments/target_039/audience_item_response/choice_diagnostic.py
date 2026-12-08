"""Measure how often the raw bank ranks a marked item above an unmarked item."""

import json
from pathlib import Path
import sys

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from experiments.neural_fulltrain_20261117.compare import paired_bootstrap
from experiments.target_039.audience_item_response.calibrate import KEYS, WORK
from experiments.target_039.production_policy_distillation.within_route.measure import load_reference


def main():
    official, meta, ranks, _, _, _ = load_reference()
    raw = pl.read_parquet(WORK / "rows.parquet").with_columns(pl.col(KEYS).cast(pl.Int64))
    data = official.join(raw, on=KEYS, how="left", validate="1:1", maintain_order="left")
    scores = data.select("signal", "placebo").to_numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Missing table values")
    y = data["target"].to_numpy().astype(bool)
    ids, starts, sizes = np.unique(data["feed_id"].to_numpy(), return_index=True, return_counts=True)
    np.testing.assert_array_equal(ids, meta["feed_id"].to_numpy())
    outcomes = np.full((len(ids), 2, 2), np.nan)
    pairs = np.zeros((len(ids), 2), np.int64)
    for i, (start, size) in enumerate(zip(starts, sizes, strict=True)):
        rows = slice(start, start + size)
        positive = y[rows]
        value = scores[rows]
        bin_id = (10 * (ranks[rows].astype(np.int64) - 1)) // size
        a, b = value[positive, None], value[~positive][None, :]
        wins = (a > b).astype(np.float64) + 0.5 * (a == b)
        same_bin = bin_id[positive, None] == bin_id[~positive][None, :]
        pairs[i] = [same_bin.size, same_bin.sum()]
        if pairs[i, 0]:
            outcomes[i, 0] = wins.mean(axis=(0, 1))
        if pairs[i, 1]:
            outcomes[i, 1] = wins[same_bin].mean(axis=0)
    report = {}
    early = meta["tuning"].to_numpy()
    users = meta["user_cluster"].to_numpy()
    for wave, group in (("early", early), ("late", ~early)):
        report[wave] = {}
        for j, name in enumerate(("within_feed", "within_feed_and_r02_decile")):
            valid = group & (pairs[:, j] > 0)
            signal, placebo = outcomes[valid, j, :].T
            contrast = paired_bootstrap(signal - placebo, users[valid])
            contrast["difference_in_pairwise_accuracy"] = contrast.pop("delta_ndcg")
            report[wave][name] = {
                "eligible_feeds": int(valid.sum()), "pairs": int(pairs[valid, j].sum()),
                "signal": float(signal.mean()), "placebo": float(placebo.mean()),
                "signal_minus_placebo": contrast,
            }
    (HERE / "choice_diagnostic.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()

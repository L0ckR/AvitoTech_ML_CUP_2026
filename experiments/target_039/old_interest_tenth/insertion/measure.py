"""Evaluate stable insertion and literal exchange with the same frozen challenger."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
sys.path.insert(0, str(HERE.parents[3]))
from evaluate import ranking_metrics
from experiments.neural_fulltrain_20261117.compare import digest, paired_bootstrap, per_feed_ndcg
from experiments.target_039.old_interest_duel.evaluate import load_candidates


def evaluate(out):
    prior = json.loads((SOURCE / "results.json").read_text())
    path = SOURCE / "choices.parquet"
    archive = SOURCE / "per_feed.parquet"
    if digest(path) != prior["sha256"]["choices"] or digest(archive) != prior["sha256"]["per_feed"]:
        raise ValueError("Archived choices or swap reference changed")
    lineup, meta, starts, sizes, ideal, _, r02, hashes = load_candidates()
    choices = pl.read_parquet(path, columns=["feed_id", "production_id"]).sort("feed_id")
    previous = pl.read_parquet(archive).sort("feed_id")
    feed_ids = meta["feed_id"].to_numpy()
    for frame in (choices, previous):
        np.testing.assert_array_equal(frame["feed_id"], feed_ids)
    chosen_id = choices["production_id"].to_numpy()
    np.testing.assert_array_equal(previous["production_id"], chosen_id)
    feed, item, pos, y = (lineup[k].to_numpy() for k in ("feed_id", "item_id", "rank", "target"))
    pos = pos.astype(np.int64)
    eligible = (pos > 10) & lineup["old_only"].to_numpy()
    has = np.logical_or.reduceat(eligible, starts)
    np.testing.assert_array_equal(chosen_id >= 0, has)
    group = np.repeat(np.arange(len(starts)), sizes)
    picked = has[group] & (item == chosen_id[group])
    np.testing.assert_array_equal(np.add.reduceat(picked.astype(int), starts), has.astype(int))
    if np.any(picked & ~eligible):
        raise ValueError("Invalid challenger for archived cohort")
    original = np.maximum.reduceat(np.where(picked, pos, -1), starts)
    dest = original[group]
    tenth = (pos == 10) & has[group]
    shifted = (pos >= 10) & (pos < dest)
    insert_pos = np.where(picked, 10, pos + shifted)
    swap_pos = np.where(picked, 10, np.where(tenth, dest, pos))
    np.testing.assert_array_equal(insert_pos[tenth], np.full(has.sum(), 11))
    np.testing.assert_array_equal(insert_pos <= 10, swap_pos <= 10)

    positions = {"r02": pos, "swap": swap_pos, "insert": insert_pos}
    scores = {}
    d = np.r_[0., 1 / np.log2(np.arange(1, pos.max() + 1) + 1.)]
    for key, ranks in positions.items():
        if len(np.unique(starts[group] + ranks - 1)) != len(pos) or np.any((ranks < 1) | (ranks > sizes[group])):
            raise ValueError(f"Invalid within-feed permutation: {key}")
        ids, values = per_feed_ndcg(feed, y, -ranks)
        np.testing.assert_array_equal(ids, feed_ids)
        scores[key] = values
    np.testing.assert_allclose(scores["r02"], r02, atol=1e-12, rtol=0)
    np.testing.assert_allclose(scores["swap"], previous["production"], atol=1e-12, rtol=0)

    # Insertion and exchange give the challenger exactly the same discount.
    # Their difference is completely accounted for by the old tenth and the intervening rows.
    row_delta = (d[insert_pos] - d[swap_pos]) * y
    contribution = {label: np.add.reduceat(np.where(mask, row_delta, 0.), starts) / ideal
                    for label, mask in (("original_tenth", tenth), ("ranks_11_to_before_challenger", shifted & ~tenth))}
    np.testing.assert_allclose(sum(contribution.values()), scores["insert"] - scores["swap"], atol=1e-12, rtol=0)
    waves = {}
    early = meta["tuning"].to_numpy()
    for name, mask in (("early", early), ("late", ~early)):
        rows = mask[group]
        for key, ranks in positions.items():
            official = ranking_metrics(feed[rows], y[rows], -ranks[rows])
            np.testing.assert_allclose(official["ndcg"], scores[key][mask].mean(), atol=1e-12, rtol=0)
        contrasts = {}
        for key in ("r02", "swap"):
            delta = scores["insert"][mask] - scores[key][mask]
            delta[np.abs(delta) < 1e-14] = 0.
            contrasts["insert_vs_" + key] = paired_bootstrap(delta, meta["user_cluster"].to_numpy()[mask])
        waves[name] = {
            "feeds": int(mask.sum()), "affected_feeds": int((has & mask).sum()),
            "candidates": int(rows.sum()), "challengers_from_rank_11": int(((original == 11) & mask).sum()),
            "ndcg": {k: float(v[mask].mean()) for k, v in scores.items()}, "contrasts": contrasts,
            "insert_minus_swap_decomposition": {k: float(v[mask].mean()) for k,v in contribution.items()},
        }
    out.mkdir(parents=True, exist_ok=True)
    output = out / "per_feed.parquet"
    meta.with_columns(pl.Series("production_id", chosen_id), pl.Series("original_position", original),
                      *[pl.Series(k, v) for k, v in {**scores, **contribution}.items()]).write_parquet(output)
    report = {
        "policy": "Reuse archived production_id on every eligible feed. Stable insertion at rank 10 shifts original ranks 10..k-1 down by one. Compare to a literal swap with the original tenth and to r02 over every feed.",
        "waves": waves, "sha256": {"choices": digest(path), "previous_per_feed": digest(archive),
                                   "r02": hashes["r02"], "per_feed": digest(output)},
    }
    (out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return waves


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    for name, wave in evaluate(parser.parse_args().output).items():
        print(name, wave, flush=True)

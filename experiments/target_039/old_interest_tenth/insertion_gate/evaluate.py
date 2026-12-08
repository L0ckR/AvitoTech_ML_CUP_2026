"""Replay a frozen insertion gate on the full randomized feeds."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
WORK = Path("/tmp/avito-old-interest-insertion-gate")
sys.path.insert(0, str(HERE.parents[3]))
from evaluate import ranking_metrics
from experiments.neural_fulltrain_20261117.compare import digest, paired_bootstrap, per_feed_ndcg
from experiments.target_039.old_interest_duel.evaluate import load_candidates


def outcome(mask, net, gain, cost, gain_pred, cost_pred, size):
    helped = int(np.sum(net[mask] > 0))
    hurt = int(np.sum(net[mask] < 0))
    n = int(mask.sum())
    return {
        "feeds": n, "helped": helped, "hurt": hurt, "neutral": n - helped - hurt,
        "challenger_gain_over_all_feeds": float(gain[mask].sum() / size),
        "shift_cost_over_all_feeds": float(cost[mask].sum() / size),
        "net_over_all_feeds": float(net[mask].sum() / size),
        "positive_deltas_over_all_feeds": float(np.maximum(net[mask], 0).sum() / size),
        "negative_deltas_over_all_feeds": float(np.minimum(net[mask], 0).sum() / size),
        "mean_predicted_gain_if_inserted": float(gain_pred[mask].mean()) if n else None,
        "mean_predicted_cost_if_inserted": float(cost_pred[mask].mean()) if n else None,
        "mean_realized_gain_if_inserted": float(gain[mask].mean()) if n else None,
        "mean_realized_cost_if_inserted": float(cost[mask].mean()) if n else None,
    }


def evaluate(path, out):
    lineup, meta, starts, sizes, ideal, _, r02, hashes = load_candidates()
    source_path = SOURCE / "insertion" / "per_feed.parquet"
    manifest = json.loads((SOURCE / "insertion" / "results.json").read_text())["sha256"]
    choices_path = SOURCE / "choices.parquet"
    if digest(source_path) != manifest["per_feed"] or digest(choices_path) != manifest["choices"]:
        raise ValueError("Original insertion artifacts have changed")
    previous = pl.read_parquet(source_path).sort("feed_id")
    choices = pl.read_parquet(choices_path, columns=["feed_id", "production_id"]).sort("feed_id")
    fields = ["feed_id", "production_id", "accept", "gain_pred", "cost_pred"]
    dec = pl.read_parquet(path, columns=fields).sort("feed_id")
    if dec.null_count().to_numpy().any() or dec.schema["accept"] != pl.Boolean:
        raise ValueError("Missing gate decisions or wrong acceptance type")
    if not all(dec.schema[k].is_integer() for k in fields[:2]):
        raise ValueError("Expected integer feed and production item IDs")
    if not all(dec.schema[k].is_float() and dec[k].is_finite().all() for k in fields[-2:]):
        raise ValueError("Expected finite estimated gains and costs")
    feed_ids = meta["feed_id"].to_numpy()
    for frame in (dec, previous, choices):
        np.testing.assert_array_equal(frame["feed_id"], feed_ids)
    selected = dec["production_id"].to_numpy()
    for frame in (choices, previous):
        np.testing.assert_array_equal(selected, frame["production_id"])
    feed, items, pos, y = (lineup[k].to_numpy() for k in ["feed_id", "item_id", "rank", "target"])
    pos = pos.astype(np.int64)
    old = lineup["old_only"].to_numpy()
    eligible = np.logical_or.reduceat(old & (pos > 10), starts)
    np.testing.assert_array_equal(eligible, selected >= 0)
    accept, gain_pred, cost_pred = (dec[k].to_numpy() for k in fields[2:])
    if np.any(gain_pred[~eligible] != 0) or np.any(cost_pred[~eligible] != 0):
        raise ValueError("Ineligible feeds must receive zero predictions")
    np.testing.assert_array_equal(accept, eligible & (gain_pred > cost_pred))

    # Construct the new ranking by removing the archived challenger and splicing
    # it into the list. Independently compute its two discount terms by position.
    always_pos = pos.copy()
    discount = np.r_[0., 1 / np.log2(1. + np.arange(1, pos.max() + 1))]
    gain, cost = np.zeros(len(starts)), np.zeros(len(starts))
    for g in np.flatnonzero(eligible):
        start, size = starts[g], sizes[g]
        block = slice(start, start + size)
        order = start + np.argsort(pos[block], kind="stable")
        where = np.flatnonzero(items[order] == selected[g])
        if len(where) != 1:
            raise ValueError("Selected production challenger must appear exactly once")
        ix = int(where[0])
        if ix < 10 or not old[order[ix]] or previous["original_position"][int(g)] != ix + 1:
            raise ValueError("Unexpected challenger position or eligibility")
        new = np.r_[order[:9], order[ix], order[9:ix], order[ix+1:]]
        always_pos[new] = np.arange(1, size+1)
        gain[g] = y[order[ix]] * (discount[10] - discount[ix+1]) / ideal[g]
        cost[g] = np.dot(y[order[9:ix]], discount[10:ix+1] - discount[11:ix+2]) / ideal[g]
    net = gain - cost
    net[np.abs(net) < 1e-14] = 0.
    gate_pos = np.where(np.repeat(accept, sizes), always_pos, pos)
    ranks = {"r02": pos, "always_insert": always_pos, "gate": gate_pos}
    ndcg = {}
    for k, values in ranks.items():
        ids, ndcg[k] = per_feed_ndcg(feed, y, -values)
        np.testing.assert_array_equal(ids, feed_ids)
    np.testing.assert_allclose(ndcg["r02"], r02, atol=1e-12, rtol=0)
    np.testing.assert_allclose(ndcg["always_insert"], previous["insert"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(ndcg["always_insert"] - r02, net, atol=1e-12, rtol=0)
    np.testing.assert_allclose(ndcg["gate"] - r02, accept * net, atol=1e-12, rtol=0)

    waves = {}
    early = meta["tuning"].to_numpy()
    users = meta["user_cluster"].to_numpy()
    for wave, mask in (("early", early), ("late", ~early)):
        row_mask = np.repeat(mask, sizes)
        n = int(mask.sum())
        for key, values in ranks.items():
            direct = ranking_metrics(feed[row_mask], y[row_mask], -values[row_mask])
            np.testing.assert_allclose(direct["ndcg"], ndcg[key][mask].mean(), atol=1e-12, rtol=0)
        chosen = mask & accept
        skipped = mask & eligible & ~accept
        rejected_delta = np.where(accept, 0., -net)
        fraction = chosen.sum() / (mask & eligible).sum()
        # Conditional on the observed outcomes and number accepted, a uniform
        # sample of this many eligible feeds has inclusion probability fraction.
        uniform_delta = fraction * net[mask].mean()
        waves[wave] = {
            "feeds": n, "candidate_rows": int(row_mask.sum()), "eligible_feeds": int((mask & eligible).sum()),
            "ndcg": {k: float(v[mask].mean()) for k,v in ndcg.items()},
            "contrasts": {
                "gate_vs_r02": paired_bootstrap((accept * net)[mask], users[mask]),
                "gate_vs_always_insert": paired_bootstrap(rejected_delta[mask], users[mask]),
                "always_insert_vs_r02": paired_bootstrap(net[mask], users[mask]),
            },
            "accepted": outcome(chosen, net, gain, cost, gain_pred, cost_pred, n),
            "skipped_eligible_if_inserted": outcome(skipped, net, gain, cost, gain_pred, cost_pred, n),
            "fixed_challenger_oracle": {
                "useful_insertions_available": int(np.sum(net[mask] > 0)),
                "delta_vs_r02_over_all_feeds": float(np.maximum(net[mask], 0.).mean()),
            },
            "uniform_selection_at_same_count": {
                "eligible_fraction_accepted": float(fraction),
                "expected_delta_vs_r02_over_all_feeds": float(uniform_delta),
                "gate_minus_expected_uniform_selection": float((net * accept)[mask].mean() - uniform_delta),
            },
        }
    out.mkdir(exist_ok=True, parents=True)
    per_feed = out / "per_feed.parquet"
    meta.join(dec, on="feed_id", validate="1:1", maintain_order="left").with_columns(
        pl.Series("eligible", eligible), pl.Series("challenger_rank", previous["original_position"]),
        pl.Series("realized_gain_if_inserted", gain), pl.Series("realized_cost_if_inserted", cost),
        *[pl.Series(k, v) for k,v in ndcg.items()],
    ).write_parquet(per_feed)
    report = {"application": "Insert the same frozen production challenger at 10 only when predicted gain exceeds predicted shift cost.",
              "metric": "Full-list NDCG over every held feed. Signs count net gains versus r02 with tolerance 1e-14.",
              "waves": waves, "sha256": {"r02": hashes["r02"], "choices": digest(choices_path),
                                         "always_insert": digest(source_path), "decisions": digest(path),
                                         "per_feed": digest(per_feed), "evaluator": digest(Path(__file__))}}
    (out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return waves


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("decisions", type=Path, nargs="?", default=WORK / "decisions.parquet")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    for wave, values in evaluate(args.decisions, args.output).items():
        print(wave, values["accepted"], values["contrasts"]["gate_vs_r02"], flush=True)

"""Independently replay one challenger/incumbent swap on official complete feeds."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from evaluate import ranking_metrics
from experiments.neural_fulltrain_20261117.compare import digest, paired_bootstrap, per_feed_ndcg
from experiments.target_039.learner.context import vectors, retrieve
from experiments.target_039.production_policy_distillation.within_route.measure import (
    FIT_END, TUNE_END, VAL, load_reference,
)

KEYS = ["feed_id", "item_id"]
PREFIXES = {"signal": "", "control": "control_", "orderfree": "orderfree_"}
CONTRASTS = [("signal", "r02"), ("signal", "control"), ("signal", "orderfree"),
             ("control", "r02"), ("orderfree", "r02"),
             ("nearest_challenger", "r02"), ("tenth_incumbent", "r02"),
             ("signal", "nearest_challenger"), ("signal", "tenth_incumbent")]


def load_candidates():
    reference, meta, base, baseline_ndcg, _, hashes = load_reference()
    book = vectors(VAL)
    arrays = []
    raw_meta = []
    cols = ["feed_id", "user_id", "timestamp", "item_id", "item_id__embedding_idx",
            "history__item_id__embedding_idx"]
    for path in sorted((VAL / "impressions").glob("*.parquet")):
        part = pl.scan_parquet(path).filter(pl.col("timestamp") > FIT_END).select(cols).collect()
        for feed, user, timestamp, items, idx, history in part.iter_rows():
            # Missing embeddings have zero cosine, below the positive threshold.
            c, _ = retrieve(book, idx)
            h, _ = retrieve(book, history[:256])
            similar = c @ h.T >= .85
            mask = similar[:, 32:].any(axis=1) & ~similar[:, :32].any(axis=1)
            arrays.append(pl.DataFrame({"feed_id": np.full(len(items), feed, np.int64),
                                        "item_id": np.asarray(items, np.int64), "old_only": mask}))
            raw_meta.append((feed, timestamp <= TUNE_END, user if user > 0 else -feed-1))
    raw_meta = pl.DataFrame(raw_meta, schema=["feed_id", "tuning", "user_cluster"], orient="row").sort("feed_id")
    for key in raw_meta.columns:
        np.testing.assert_array_equal(raw_meta[key], meta[key])
    lineup = pl.concat(arrays).sort(KEYS)
    if not lineup.select(KEYS).equals(reference.select(KEYS)):
        raise ValueError("Raw old-interest masks and official candidate keys disagree")
    _, starts, sizes = np.unique(lineup["feed_id"].to_numpy(), return_index=True, return_counts=True)
    pos = np.repeat(sizes, sizes) + 1 - base.astype(np.int64)
    target = reference["target"].to_numpy().astype(np.int64)
    positive_counts = np.add.reduceat(target, starts)
    ideal = np.r_[0., (1 / np.log2(np.arange(max(sizes)) + 2)).cumsum()][positive_counts]
    lineup = lineup.with_row_index("row").with_columns(pl.Series("rank", pos), pl.Series("target", target))
    audit = [
        (len(lineup), 662210), (int(meta["tuning"].sum()), 2069),
        (int((~meta["tuning"]).sum()), 4811),
        (int(((pos > 10) & lineup["old_only"].to_numpy()).sum()), 30531+68682),
    ]
    if any(actual != expected for actual, expected in audit):
        raise ValueError(f"Unexpected reference coverage: {audit}")
    return lineup, raw_meta, starts, sizes, ideal, base, baseline_ndcg, hashes


def read_decisions(path, meta):
    decisions = pl.read_parquet(path).sort("feed_id")
    if not decisions.schema["feed_id"].is_integer():
        raise ValueError("Expected integer feed IDs")
    np.testing.assert_array_equal(decisions["feed_id"], meta["feed_id"])
    for prefix in PREFIXES.values():
        ids = [prefix+"challenger_id", prefix+"incumbent_id"]
        accept = prefix+"accept"
        if any(not decisions.schema[k].is_integer() or decisions[k].null_count() for k in ids):
            raise ValueError("A swap needs two non-null integer item IDs, or two -1 markers")
        if decisions.schema[accept] != pl.Boolean or decisions[accept].null_count():
            raise ValueError("Swap acceptance must be a non-null boolean")
        c, i = (decisions[k].to_numpy() for k in ids)
        if np.any((c < -1) | (i < -1) | ((c == -1) != (i == -1)) | (decisions[accept].to_numpy() & (c == -1))):
            raise ValueError("Malformed absent pair or acceptance without a pair")
    return decisions


def replay_arm(lineup, decisions, prefix, ideal, base, baseline_ndcg, feed_ids):
    pairs = decisions.select("feed_id", pl.col(prefix+"challenger_id").alias("c"),
                             pl.col(prefix+"incumbent_id").alias("i"), pl.col(prefix+"accept").alias("accepted"))
    for idcol in ["c", "i"]:
        names = ["row", "rank", "target", "old_only"]
        lookup = lineup.select("feed_id", pl.col("item_id").alias(idcol),
                               *[pl.col(k).alias(idcol+"_"+k) for k in names])
        pairs = pairs.join(lookup, on=["feed_id", idcol], how="left", maintain_order="left", validate="m:1")
    proposed = pairs["c"].to_numpy() >= 0
    for name in ["c_row", "i_row"]:
        np.testing.assert_array_equal(pairs[name].is_not_null(), proposed)
    if pairs.filter(pl.col("c") >= 0).filter(
            ~pl.col("c_old_only") | (pl.col("c_rank") <= 10) | (pl.col("i_rank") > 10)).height:
        raise ValueError("Proposed pair violates the challenger or top-ten eligibility rule")
    accept = pairs["accepted"].to_numpy()
    y_c, y_i = (pairs[k].fill_null(0).to_numpy().astype(int) for k in ["c_target", "i_target"])
    rc, ri = (pairs[k].fill_null(1).to_numpy() for k in ["c_rank", "i_rank"])
    weight = 1 / np.log2(1+ri) - 1 / np.log2(1+rc)
    pair_gain = np.divide((y_c-y_i) * weight, ideal, out=np.zeros(len(ideal)), where=ideal > 0)
    swapped = base.copy()
    crows, irows = (pairs.filter(accept)[k].to_numpy() for k in ["c_row", "i_row"])
    swapped[crows], swapped[irows] = base[irows], base[crows]
    if np.count_nonzero(swapped != base) != 2 * int(accept.sum()):
        raise ValueError("Expected exactly two changed positions for every accepted pair")
    ids, ndcg = per_feed_ndcg(lineup["feed_id"].to_numpy(), lineup["target"].to_numpy(), swapped)
    np.testing.assert_array_equal(ids, feed_ids)
    np.testing.assert_allclose(ndcg-baseline_ndcg, pair_gain * accept, rtol=0, atol=1e-12)
    # Keep exact zeros for unaltered/equal-label cases in the paired bootstrap.
    return pairs, pair_gain, swapped, baseline_ndcg + pair_gain * accept


def opportunity_counts(pairs, opportunities):
    proposed = pairs["c"].to_numpy() >= 0
    accepted = pairs["accepted"].to_numpy()
    c, i = (pairs[k].fill_null(-1).to_numpy() for k in ["c_target", "i_target"])
    groups = {}
    for name, mask in (("before_threshold", proposed), ("accepted", accepted),
                       ("proposed_but_rejected", proposed & ~accepted)):
        selected = opportunities & mask
        counts = {
            "unmarked_challenger_despite_available_positive": int((selected & (c == 0)).sum()),
            "marked_challenger_but_marked_incumbent": int((selected & (c == 1) & (i == 1)).sum()),
            "both_items_chosen_correctly": int((selected & (c == 1) & (i == 0)).sum()),
        }
        if sum(counts.values()) != int(selected.sum()):
            raise ValueError("Pair selection outcomes do not partition the opportunity feeds")
        groups[name] = {"count": int(selected.sum()), **counts}
    for k, all_count in groups["before_threshold"].items():
        if all_count != groups["accepted"][k] + groups["proposed_but_rejected"][k]:
            raise ValueError("Proposed opportunity outcomes disagree with accepted/rejected counts")
    missing = int((opportunities & ~proposed).sum())
    if missing + groups["before_threshold"]["count"] != int(opportunities.sum()):
        raise ValueError("Incomplete opportunity accounting")
    return {"feeds": int(opportunities.sum()), "no_proposal": missing, **groups}


def counts(pairs, take, gains):
    c, i = (pairs[k].fill_null(-1).to_numpy() for k in ["c_target", "i_target"])
    report = {}
    for name, subset in (("selected_before_threshold", pairs["c"].to_numpy() >= 0),
                         ("accepted", pairs["accepted"].to_numpy())):
        keep = take & subset
        help_count, hurt_count = int((keep & (c > i)).sum()), int((keep & (c < i)).sum())
        both_zero = int((keep & (c == 0) & (i == 0)).sum())
        both_positive = int((keep & (c == 1) & (i == 1)).sum())
        report[name] = {
            "count": int(keep.sum()), "helped": help_count, "hurt": hurt_count,
            "neutral": both_zero+both_positive, "both_zero": both_zero, "both_positive": both_positive,
            "wins_among_discordant": help_count / (help_count + hurt_count) if help_count + hurt_count else None,
            "gain_contribution_over_all_feeds": float(np.maximum(gains[keep], 0.).sum()/take.sum()),
            "loss_contribution_over_all_feeds": float(np.minimum(gains[keep], 0.).sum()/take.sum()),
            "mean_delta_over_all_feeds": float(gains[keep].sum()/take.sum()),
        }
        if help_count + hurt_count + both_zero + both_positive != keep.sum():
            raise ValueError("Exhaustive selected-pair outcomes failed to partition")
    return report


def evaluate(path, output):
    lineup, meta, starts, sizes, ideal, base, r02, hashes = load_candidates()
    decisions = read_decisions(path, meta)
    feed, y = (lineup[k].to_numpy() for k in ["feed_id", "target"])
    eligible = (lineup["rank"].to_numpy() > 10) & lineup["old_only"].to_numpy()
    n = np.add.reduceat(eligible.astype(int), starts)
    position = lineup["rank"].to_numpy()
    deepest_marked = np.maximum.reduceat(np.where(eligible & (y == 1), position, 0), starts)
    first_unmarked = np.minimum.reduceat(np.where((position <= 10) & (y == 0), position, 11), starts)
    has_helpful_pair = (deepest_marked > 10) & (first_unmarked <= 10)
    ideal_swap = np.zeros(len(starts))
    ideal_swap[has_helpful_pair] = (
        1 / np.log2(1 + first_unmarked[has_helpful_pair])
        - 1 / np.log2(1 + deepest_marked[has_helpful_pair])
    ) / ideal[has_helpful_pair]
    early, users = (meta[k].to_numpy() for k in ["tuning", "user_cluster"])
    forecasts = {arm: replay_arm(lineup, decisions, prefix, ideal, base, r02, meta["feed_id"].to_numpy())
                 for arm, prefix in PREFIXES.items()}
    # Factor the choice into its two sides while preserving the frozen acceptance gate.
    accept = forecasts["signal"][0]["accepted"].to_numpy()
    best_rank = np.minimum.reduceat(np.where(eligible, position, np.iinfo("int32").max), starts)
    item = lineup["item_id"].to_numpy()
    nearest = np.maximum.reduceat(np.where(eligible & (position == np.repeat(best_rank, sizes)), item, -1), starts)
    tenth = np.maximum.reduceat(np.where(position == 10, item, -1), starts)
    for arm, c, i in [
        ("nearest_challenger", nearest, decisions["incumbent_id"].to_numpy()),
        ("tenth_incumbent", decisions["challenger_id"].to_numpy(), tenth),
    ]:
        paired_rule = meta.select("feed_id").with_columns(
            pl.Series("challenger_id", np.where(accept, c, -1)),
            pl.Series("incumbent_id", np.where(accept, i, -1)), pl.Series("accept", accept))
        forecasts[arm] = replay_arm(lineup, paired_rule, "", ideal, base, r02, meta["feed_id"].to_numpy())
    scores = {"r02": r02, **{k: result[-1] for k,result in forecasts.items()}}
    per_feed = meta.with_columns(pl.Series("candidates", sizes), pl.Series("old_challengers", n), pl.Series("r02", r02))
    for name, (pairs, gains, _, ndcg) in forecasts.items():
        cols = ["c", "i", "c_rank", "i_rank", "c_target", "i_target", "accepted"]
        per_feed = per_feed.hstack(pairs.select([pl.col(c).alias(name+"_"+c) for c in cols])).with_columns(
            pl.Series(name+"_if_swapped_delta", gains), pl.Series(name, ndcg))
    waves = {}
    for name, take in (("early",early), ("late",~early)):
        use = np.repeat(take, sizes)
        for arm, ordinal in [("r02", base), *[(k,result[2]) for k,result in forecasts.items()]]:
            official = ranking_metrics(feed[use], y[use], ordinal[use])
            np.testing.assert_allclose(official["ndcg"], scores[arm][take].mean(), rtol=0, atol=1e-12)
        waves[name] = {
            "feeds": int(take.sum()), "rows": int(use.sum()), "eligible_feeds": int((take & (n>0)).sum()),
            "eligible_pairs": int((n[take] * np.minimum(10,sizes[take])).sum()),
            "feeds_with_any_helpful_eligible_pair": int((take & has_helpful_pair).sum()),
            "oracle_best_eligible_swap_or_abstain": float(ideal_swap[take].mean()),
            "ndcg": {arm: float(value[take].mean()) for arm,value in scores.items()},
            "outcomes": {arm: counts(result[0], take, result[1]) for arm,result in forecasts.items()},
            "opportunity_outcomes": {arm: opportunity_counts(result[0], take & has_helpful_pair)
                                     for arm,result in forecasts.items()},
            "contrasts": {f"{a}_vs_{b}": paired_bootstrap((scores[a]-scores[b])[take], users[take]) for a,b in CONTRASTS},
        }
    output.mkdir(parents=True, exist_ok=True)
    per_feed_path = output/"per_feed.parquet"
    per_feed.write_parquet(per_feed_path)
    result = {"waves": waves, "primary": "One accepted literal two-position swap per feed at most; full-list NDCG averaged over all feeds.",
              "outcomes": "Helped or hurt requires opposite observed labels. Neutral swaps are split into both positive and both zero.",
              "fixed_gate_diagnostics": "On exactly the primary model's accepted feeds, nearest_challenger takes the highest-ranking eligible old-only challenger and retains the chosen incumbent; tenth_incumbent retains the chosen challenger and always displaces rank 10.",
              "raw_checks": "Old-only computed from official per-split embeddings, raw history positions 33–256 and 1–32; verified raw candidate keys, labels, users, waves, ranks and reference NDCG.",
              "sha256": {**hashes, "decisions": digest(path), "per_feed": digest(per_feed_path), "evaluator": digest(Path(__file__))}}
    (output/"results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    return waves


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("decisions", type=Path)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    for wave, result in evaluate(args.decisions, args.output).items():
        print(wave, result["outcomes"]["signal"]["accepted"], result["contrasts"]["signal_vs_r02"], flush=True)

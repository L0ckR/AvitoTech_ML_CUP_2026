"""Score one compulsory tenth-place swap wherever an old-interest candidate exists."""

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
from experiments.neural_fulltrain_20261117.compare import digest, paired_bootstrap
from experiments.target_039.old_interest_duel.evaluate import load_candidates, replay_arm

ARMS = ("model", "nearest", "orderfree", "production")
CONTRASTS = (("model", "r02"), ("nearest", "r02"), ("orderfree", "r02"),
             ("model", "nearest"), ("model", "orderfree"), ("orderfree", "nearest"),
             ("production", "r02"), ("production", "nearest"), ("model", "production"))


def choice_contrast(chosen, reference, users):
    delta = chosen.astype(float) - reference
    inference = paired_bootstrap(delta, users)
    inference["difference_in_hit_rate"] = inference.pop("delta_ndcg")
    out = {"first_only": int(((chosen == 1) & (reference == 0)).sum()),
           "second_only": int(((chosen == 0) & (reference == 1)).sum()),
           "both_positive": int(((chosen == 1) & (reference == 1)).sum()),
           "neither_positive": int(((chosen == 0) & (reference == 0)).sum())}
    assert sum(out.values()) == len(chosen)
    return {**out, "paired_user_bootstrap": inference}


def choice_summary(mask, labels, selected_ids, users):
    compared = ((a,b) for a,b in CONTRASTS if b != "r02")
    return {
        "feeds": int(mask.sum()),
        "hits": {arm: int(y[mask].sum()) for arm,y in labels.items()},
        "hit_rate": {arm: float(y[mask].mean()) for arm,y in labels.items()},
        "comparisons": {
            f"{a}_vs_{b}": {
                **choice_contrast(labels[a][mask], labels[b][mask], users[mask]),
                "different_chosen_ids": int((selected_ids[a][mask] != selected_ids[b][mask]).sum())}
            for a,b in compared},
    }


def depth_decomposition(arm, wave, eligible, labels, pairs, scores, incumbent_y, ideal):
    select = wave & eligible
    hit = labels[arm] == 1
    reference_hit = labels["nearest"] == 1
    arm_rank = pairs[arm]["c_rank"].fill_null(1).to_numpy()
    nearest_rank = pairs["nearest"]["c_rank"].fill_null(1).to_numpy()
    difference = scores[arm] - scores["nearest"]
    groups = {"first_only": hit & ~reference_hit, "nearest_only": reference_hit & ~hit,
              "both_positive": hit & reference_hit, "both_zero": ~hit & ~reference_hit}

    def describe(mask):
        selected = select & mask
        return {"feeds": int(selected.sum()), "contribution_to_full_delta": float(difference[selected].sum() / wave.sum())}

    components = {k: describe(v) for k,v in groups.items()}
    np.testing.assert_allclose(sum(v["contribution_to_full_delta"] for v in components.values()),
                               difference[wave].mean(), atol=1e-12, rtol=0)
    zero_and_deeper = select & groups["both_zero"] & (incumbent_y == 1) & (arm_rank != nearest_rank)
    # The same positive item from tenth falls farther when the winning contender is deeper.
    if np.any(arm_rank[zero_and_deeper] <= nearest_rank[zero_and_deeper]):
        raise ValueError("The nearest admissible candidate must have the smallest original rank")
    discount_loss = ((1/np.log2(arm_rank[zero_and_deeper] + 1.) - 1/np.log2(nearest_rank[zero_and_deeper] + 1.))
                     / ideal[zero_and_deeper])
    np.testing.assert_allclose(discount_loss, difference[zero_and_deeper], atol=1e-12, rtol=0)
    np.testing.assert_allclose(difference[select & groups["both_zero"] & ~zero_and_deeper], 0., atol=1e-12, rtol=0)
    depth = describe(zero_and_deeper)
    depth.update(first_mean_original_position=float(arm_rank[zero_and_deeper].mean()) if depth["feeds"] else None,
                 nearest_mean_original_position=float(nearest_rank[zero_and_deeper].mean()) if depth["feeds"] else None)
    return {"by_challenger_labels": components, "both_zero_tenth_positive_different_positions": depth,
            "net_on_feeds_with_either_challenger_positive": describe(hit | reference_hit)}


def evaluate(path, output):
    lineup, meta, starts, sizes, ideal, base, r02, hashes = load_candidates()
    keys = meta["feed_id"].to_numpy()
    feed = lineup["feed_id"].to_numpy()
    pos = lineup["rank"].to_numpy()
    item = lineup["item_id"].to_numpy()
    y = lineup["target"].to_numpy()
    valid = lineup["old_only"].to_numpy() & (pos > 10)
    n = np.add.reduceat(valid.astype(int), starts)
    eligible = n > 0
    npos = np.add.reduceat((valid & (y == 1)).astype(int), starts)
    best_rank = np.minimum.reduceat(np.where(valid, pos, pos.max() + 1), starts)
    nearest = np.maximum.reduceat(np.where(valid & (pos == np.repeat(best_rank, sizes)), item, -1), starts)
    incumbent = np.maximum.reduceat(np.where(pos == 10, item, -1), starts)
    tenth = np.where(eligible, incumbent, -1)
    supplied = [a for a in ARMS if a != "nearest"]
    forecasts = pl.read_parquet(path, columns=["feed_id", *(a+"_id" for a in supplied)]).sort("feed_id")
    for field in forecasts.columns:
        if not forecasts.schema[field].is_integer() or forecasts[field].null_count():
            raise ValueError(f"Expected integer IDs for {field}")
    np.testing.assert_array_equal(forecasts["feed_id"].to_numpy(), keys)
    selected = {"nearest": nearest, **{a: forecasts[a+"_id"].to_numpy() for a in supplied}}
    picks, scores, gains, ranks, labels = {}, {"r02": r02}, {}, {"r02": base}, {}
    per_feed = meta.with_columns(pl.Series("candidates", sizes), pl.Series("eligible_challengers", n),
                                 pl.Series("marked_challengers", npos), pl.Series("tenth_id", tenth),
                                 pl.Series("r02", r02))
    for arm in ARMS:
        selected_id = selected[arm]
        if (selected_id[~eligible] != -1).any() or (selected_id[eligible] < 0).any():
            raise ValueError("A swap must be proposed exactly when a challenger exists")
        choices = meta.select("feed_id").with_columns(
            pl.Series("challenger_id", selected_id).cast(pl.Int64), pl.Series("incumbent_id", tenth),
            pl.Series("accept", eligible))
        pairs, gains[arm], ranks[arm], scores[arm] = replay_arm(lineup, choices, "", ideal, base, r02, keys)
        np.testing.assert_array_equal(pairs.filter(eligible)["i_rank"].to_numpy(), np.full(eligible.sum(),10))
        picks[arm] = pairs
        labels[arm] = pairs["c_target"].fill_null(0).to_numpy()
        np.testing.assert_array_equal(selected_id[n==1], nearest[n==1])
        per_feed = per_feed.with_columns(pl.Series(arm+"_id", selected_id), pl.Series(arm, scores[arm]),
                                         pairs["c_target"].alias(arm+"_target"), pairs["c_rank"].alias(arm+"_position"))
    incumbent_y = picks["nearest"]["i_target"].fill_null(0).to_numpy()
    per_feed = per_feed.with_columns(picks["nearest"]["i_target"].alias("tenth_target"))
    old_gate_path = ROOT / "experiments/target_039/old_interest_duel/decisions.parquet"
    old_gate_frame = pl.read_parquet(old_gate_path, columns=["feed_id","accept"]).sort("feed_id")
    np.testing.assert_array_equal(old_gate_frame["feed_id"], keys)
    old_gate = old_gate_frame["accept"].to_numpy()
    if old_gate_frame.schema["accept"] != pl.Boolean or old_gate_frame["accept"].null_count() or (old_gate & ~eligible).any():
        raise ValueError("Invalid archived acceptance gate")
    per_feed = per_feed.with_columns(pl.Series("previous_duel_accept", old_gate))
    gated = {"r02": r02}
    for arm in ("model", "nearest"):
        decisions = meta.select("feed_id").with_columns(pl.Series("challenger_id", selected[arm]).cast(pl.Int64),
                          pl.Series("incumbent_id", tenth), pl.Series("accept", old_gate))
        _, _, gated_rank, gated[arm] = replay_arm(lineup, decisions, "", ideal, base, r02, keys)
        np.testing.assert_allclose(gated[arm], r02 + old_gate*gains[arm], atol=1e-12, rtol=0)
        per_feed = per_feed.with_columns(pl.Series("previous_gate_"+arm, gated[arm]))
    deepest_pos = np.maximum.reduceat(np.where(valid & (y==1),pos,0),starts)
    helpful = (deepest_pos>10) & (incumbent_y==0)
    oracle = np.zeros(len(keys))
    oracle[helpful] = (1/np.log2(11) - 1/np.log2(deepest_pos[helpful]+1)) / ideal[helpful]
    # If every challenger is unmarked and the incumbent marked, the nearest swap loses least.
    unavoidable = eligible & (npos == 0) & (incumbent_y == 1)
    forced_oracle = np.where(unavoidable, gains["nearest"], oracle)
    for arm in ARMS:
        if np.any(gains[arm] - forced_oracle > 1e-12):
            raise ValueError("Fixed-tenth oracle must dominate every feasible forced swap")
    early, users = (meta[col].to_numpy() for col in ["tuning", "user_cluster"])
    waves = {}
    for name, mask in (("early",early), ("late",~early)):
        row_mask = np.repeat(mask, sizes)
        for arm, rank in ranks.items():
            official = ranking_metrics(feed[row_mask], y[row_mask], rank[row_mask])
            assert official["groups"] == mask.sum()
            np.testing.assert_allclose(official["ndcg"], scores[arm][mask].mean(), atol=1e-12, rtol=0)
        swaps = {}
        swap = mask & eligible
        for arm in ARMS:
            c = labels[arm][swap]
            i = incumbent_y[swap]
            swaps[arm] = {"helped": int((c>i).sum()), "hurt": int((c<i).sum()),
                          "both_positive": int(((c==1)&(i==1)).sum()), "both_zero": int(((c==0)&(i==0)).sum())}
            assert sum(swaps[arm].values()) == int(swap.sum())
            np.testing.assert_array_equal(np.sign(gains[arm][swap]), c.astype(float)-i)
        decompositions = {
            arm+"_vs_nearest": depth_decomposition(arm, mask, eligible, labels, picks, scores, incumbent_y, ideal)
            for arm in ("model", "production")
        }
        waves[name] = {
            "feeds": int(mask.sum()), "rows": int(row_mask.sum()), "eligible_candidates": int(n[mask].sum()),
            "eligible_feeds": int(swap.sum()), "no_challenger_feeds": int((mask & ~eligible).sum()),
            "exactly_one_challenger_feeds": int((mask & (n==1)).sum()),
            "choice": {sub: choice_summary(mask & select, labels, selected, users) for sub,select in (
                ("all_eligible",eligible), ("at_least_two",n>=2), ("at_least_two_and_any_positive",(n>=2)&(npos>0)))},
            "swaps": swaps, "ndcg_all_feeds": {a: float(v[mask].mean()) for a,v in scores.items()},
            "ndcg_contrasts": {f"{a}_vs_{b}": paired_bootstrap((scores[a]-scores[b])[mask], users[mask])
                               for a,b in CONTRASTS},
            "paired_ndcg_depth_decomposition": decompositions,
            "oracle_positive_challenger_and_optional_tenth_swap": {"feeds_with_helpful_swap": int((mask & helpful).sum()),
                                                                   "delta_vs_r02": float(oracle[mask].mean())},
            "oracle_compulsory_tenth_swap": {"unavoidable_hurt_feeds": int((mask & unavoidable).sum()),
                                            "delta_vs_r02": float(forced_oracle[mask].mean())},
            "previous_gate_diagnostic": {
                "accepted_feeds": int((mask & old_gate).sum()),
                "hits": {a: int(labels[a][mask & old_gate].sum()) for a in ("model", "nearest")},
                "choice_comparison": choice_contrast(labels["model"][mask & old_gate], labels["nearest"][mask & old_gate],
                                                     users[mask & old_gate]),
                "ndcg_all_feeds": {a: float(v[mask].mean()) for a,v in gated.items()},
                "ndcg_contrasts": {f"{a}_vs_{b}": paired_bootstrap((gated[a]-gated[b])[mask], users[mask])
                                   for a,b in (("model","r02"), ("nearest","r02"), ("model","nearest"))}
            },
        }
    assert [w["previous_gate_diagnostic"]["accepted_feeds"] for w in waves.values()] == [114,253]
    output.mkdir(parents=True, exist_ok=True)
    out = output / "per_feed.parquet"
    per_feed.write_parquet(out)
    result = {
        "primary_choice": "Probability of selecting a marked challenger on feeds with two or more eligible alternatives; each feed gets one vote.",
        "ranking": "Compulsory one-for-one exchange with exactly the original r02 rank 10 whenever eligible. All metrics include all original candidates. Full NDCG is averaged over every feed in its wave.",
        "raw_checks": "Old-only cohort recomputed from 128D official embeddings; r02 ordinals, selected ID validity, hidden outcomes and complete feed keys verified against archive. Literal swaps verified with direct discount arithmetic and the official ranking scorer.",
        "orderfree": "Reduced comparator without detailed chronology and new geometry.",
        "production": "Challenger chosen by frozen neural production score before randomized adaptation.",
        "previous_gate_diagnostic": "Keep precisely the archived accept flag from the preceding old-interest duel; all other feeds keep r02.",
        "waves": waves,
        "sha256": {**hashes, "choices": digest(path), "per_feed": digest(out), "previous_gate": digest(old_gate_path),
                   "evaluator": digest(Path(__file__))},
    }
    (output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    return waves


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("choices", type=Path)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    for wave, data in evaluate(args.choices, args.output).items():
        print(wave, data["choice"]["at_least_two"]["hits"], data["ndcg_all_feeds"], flush=True)

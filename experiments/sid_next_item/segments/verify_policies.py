"""Independently replay selected segment policies on keyed validation rankings."""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from history_segments import CONTROLS, HERE, ROOT, interaction, rule_mask

sys.path[:0] = [
    str(ROOT / "experiments/sid_next_item"),
    str(ROOT / "experiments/neural_fulltrain_20261117"),
]
from assess_next import model_records, rank_variants
from compare import per_feed_ndcg
from joint_analysis import holm, paired_statistics

MAIN = Path("/tmp/avito-fulltrain/results/train-r02")
RUNS = Path("/tmp/avito-fulltrain/sid-next-results/sid-next/runs")


def source_predictions():
    from assess_next import pilot

    keys, feeds = pilot.raw_validation(
        Path("/tmp/avito-model-plan/real_val/impressions")
    )
    specs, _ = model_records(RUNS, None)
    ranks = rank_variants(MAIN, specs, keys, True)
    ids = keys["feed_id"].to_numpy()
    expected_ids, row_counts = np.unique(ids, return_counts=True)
    np.testing.assert_array_equal(expected_ids, feeds["feed_id"].to_numpy())
    return keys, feeds, row_counts, ranks


def summarize_policy(picked, test_picked, keys, feeds, counts, ranks, table):
    feed_ids, targets = (keys[name].to_numpy() for name in ("feed_id", "target"))
    choose = np.repeat(picked, counts)
    per_feed = {
        name: per_feed_ndcg(
            feed_ids, targets, np.where(choose, ranks[col], ranks["r02"])
        )[1]
        for name, col in (("behavioral", "deployment_behavioral"), *CONTROLS.items())
    }
    baseline = table["r02"].to_numpy()
    expected = np.where(picked, table["deployment_behavioral"].to_numpy(), baseline)
    np.testing.assert_allclose(per_feed["behavioral"], expected, rtol=0, atol=1e-12)
    users = feeds["user_cluster"].to_numpy()
    early = feeds["tuning"].to_numpy()
    results = {"test_feeds": int(test_picked.sum())}
    for name, split in (("early", early), ("late", ~early)):
        affected = picked & split
        result = {
            "segment_feeds": int(affected.sum()),
            "split_feeds": int(split.sum()),
            "ndcg_all_feeds": float(per_feed["behavioral"][split].mean()),
            "vs_full_behavioral": paired_statistics(
                per_feed["behavioral"][split]
                - table["deployment_behavioral"].to_numpy()[split],
                users[split],
            ),
        }
        for control, column in CONTROLS.items():
            delta = per_feed["behavioral"] - per_feed[control]
            ungated = (
                table["deployment_behavioral"].to_numpy() - table[column].to_numpy()
            )
            result[control] = {
                "in_segment": paired_statistics(delta[affected], users[affected]),
                "gated_overall": paired_statistics(delta[split], users[split]),
                "effect_outside_segment": float(ungated[split & ~picked].mean()),
                "interaction": interaction(ungated[split], users[split], picked[split]),
            }
        results[name] = result
    return results


def main():
    history = json.loads((HERE / "history-results.json").read_text())
    model = json.loads((HERE / "model_optional/results.json").read_text())
    val = pl.read_parquet(HERE / "history-val.parquet").sort("feed_id")
    test = pl.read_parquet(HERE / "history-test.parquet").sort("feed_id")
    keys, feeds, counts, ranks = source_predictions()
    np.testing.assert_array_equal(
        val["feed_id"].to_numpy(), feeds["feed_id"].to_numpy()
    )
    policies = {}
    for row in history["rules"]:
        if row["rule"] in (history["selected"], "slate_coarse_overlap_low"):
            rule = (row["rule"], row["feature"], *row["limits"], *row["eligibility"])
            policies[row["rule"]] = (rule_mask(val, rule), rule_mask(test, rule))
    size_rules = {
        "slate_up_to_50": (1, 50),
        "slate_51_to_119": (51, 119),
        "slate_120_or_more": (120, None),
    }
    for name, (low, high) in size_rules.items():
        rule = (name, "slate_size", low, high, None, None)
        policies[name] = (rule_mask(val, rule), rule_mask(test, rule))
    verified = {
        name: summarize_policy(*masks, keys, feeds, counts, ranks, val)
        for name, masks in policies.items()
    }
    np.testing.assert_allclose(
        verified[history["selected"]]["late"]["r02"]["gated_overall"]["delta_ndcg"],
        history["policy"]["late"]["gated_vs_control"]["r02"]["delta_ndcg"],
        rtol=0,
        atol=1e-12,
    )
    raw_tests = {}
    for row in history["rules"]:
        raw_tests[f"history/{row['rule']}"] = row["late_joint_p"]
    for name, row in model["segments"].items():
        gains = (entry["delta_ndcg"] for entry in row["late"].values())
        raw_tests[f"model/{name}"] = (
            row["late_joint_p"] if all(gain > 0 for gain in gains) else 1.0
        )
    for name in size_rules:
        segment = verified[name]["late"]
        stats = [segment[control]["in_segment"] for control in ("r02", "shuffle")]
        raw_tests[f"fixed_size/{name}"] = (
            max(s["p_signflip_two_sided"] for s in stats)
            if all(s["delta_ndcg"] > 0 for s in stats)
            else 1.0
        )
    adjusted = dict(zip(raw_tests, holm(list(raw_tests.values())).tolist()))
    output = {
        "replayed_validation_feeds": len(feeds),
        "replayed_validation_candidate_rows": len(keys),
        "policies": verified,
        "raw_joint_p_values": raw_tests,
        "joint_holm_all_families": adjusted,
    }
    (HERE / "policy-results.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {
                "verified": list(verified),
                "conditions": len(adjusted),
                "min_adjusted_p": min(adjusted.values()),
            }
        )
    )


if __name__ == "__main__":
    main()

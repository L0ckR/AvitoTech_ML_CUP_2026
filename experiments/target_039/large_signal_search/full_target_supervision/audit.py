"""Trace training volume and the remaining randomized refit's test/public footprint."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LARGE = HERE.parent
TARGET = LARGE.parent
ALL = TARGET.parent
ROOT = ALL.parent


def get(file):
    return json.loads(file.read_text())


def main():
    foundation = {}
    for seed in (42, 666, 2026):
        file = ROOT / f"solution/history-neural-fulltrain-r02/seed-{seed}/run.json"
        card = get(file)
        p = card["pretraining"]
        foundation[seed] = dict(
            production_feeds=p["feeds"],
            production_candidates=p["candidates"],
            shards=len(p["parts"]),
            native_fit_feeds=card["protocol"]["fit_feeds"],
            native_best_epoch=card["selected_epoch"],
        )
    all_val = get(TARGET / "full_randomized_refit/protocol.json")
    result = get(TARGET / "full_randomized_refit/public-result.json")
    selected = get(TARGET / "position_permutation/refit/gate120/submission.json")
    choice = get(LARGE / "choice_expert/release/submission.json")
    covis = get(LARGE / "exact_covisits/recent/submission.json")
    assert selected["incumbent_sha256"] == result["local_sha256"]
    assert choice["incumbent_sha256"] == selected["sha256"]
    mix = get(LARGE / "source_audit/lengths.json")["bins"]
    cohorts = []
    for lo, high, name, feeds, rows, n_random in [
        (
            0,
            50,
            "all_randomized_refit",
            selected["short_feeds"] - selected["preserved_sid_51_119_feeds"],
            selected["bit_identical_short_rows"]
            - selected["preserved_sid_51_119_rows"],
            14423,
        ),
        (
            51,
            119,
            "sid_with_native_r02",
            selected["preserved_sid_51_119_feeds"],
            selected["preserved_sid_51_119_rows"],
            7543,
        ),
        (
            120,
            350,
            "selected_long_with_native_r02",
            selected["long_feeds"],
            selected["bit_identical_to_long_inference_rows"],
            7543,
        ),
    ]:
        public_count = sum(
            b["public"] for b in mix if lo <= b["lo"] and b["hi"] <= high
        )
        cohorts.append(
            dict(
                source=name,
                test_feeds=feeds,
                test_rows=rows,
                random_impressions_for_backbone=n_random,
                inferred_public_feed_count=public_count,
                inferred_public_fraction=public_count / 8580.0,
            )
        )
    assert sum(r["test_feeds"] for r in cohorts) == selected["feeds"]
    assert sum(r["test_rows"] for r in cohorts) == selected["rows"]
    assert sum(r["inferred_public_feed_count"] for r in cohorts) == 8580
    prior = 0.3727161009
    out = dict(
        public_reference=prior,
        full_refit_public=float(result["public_ndcg"]),
        full_refit_public_delta_over_sid=float(result["public_ndcg"]) - 0.3712389451,
        original_r02_by_seed=foundation,
        official_randomized_refit=all_val["training"],
        base_order=cohorts,
        raw_score_distribution="For all lengths, the base maps that length-specific order onto the three original r02 logits.",
        joint_replay=get(TARGET / "joint_training/protocol.json")["sources"],
        choice_head=dict(
            clean_calibration=choice["calibration_feeds"],
            production_fit=get(LARGE / "choice_expert/training-42.json")["fit_feeds"],
        ),
        exact_covisit_ref_sha256=covis["sha256"],
        observed_gap_to_point39=0.39 - prior,
        long_only_delta_needed_if_other_scores_untouched=(0.39 - prior)
        / cohorts[2]["inferred_public_fraction"],
    )
    (HERE / "audit.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out["long_only_delta_needed_if_other_scores_untouched"])


if __name__ == "__main__":
    main()

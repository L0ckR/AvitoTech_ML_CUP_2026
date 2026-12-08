"""Measure the magnitude of the full width trial's changes to heldout score functions."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.neural_fulltrain_20261117.compare import ordinal, paired_bootstrap, per_feed_ndcg
from experiments.target_039.production_coverage.full_compare import load_prediction, load_reference
from experiments.target_039.wide_ranker.replay import R02, SEEDS, SID_CACHE, VAL, sources_for


def compare_changes(first, second, starts, lengths, selected):
    first -= np.repeat(np.add.reduceat(first, starts) / lengths, lengths)
    second -= np.repeat(np.add.reduceat(second, starts) / lengths, lengths)
    narrow = np.add.reduceat(first**2, starts) / lengths
    wide = np.add.reduceat(second**2, starts) / lengths
    cross = np.add.reduceat(first * second, starts) / lengths
    result = {}
    for wave, mask in selected.items():
        v_narrow, v_wide = narrow[mask].mean(), wide[mask].mean()
        result[wave] = {
            "feeds": int(mask.sum()),
            "narrow_centered_logit_rms": float(np.sqrt(v_narrow)),
            "wide_centered_logit_rms": float(np.sqrt(v_wide)),
            "wide_over_narrow_rms": float(np.sqrt(v_wide / v_narrow)),
            "score_update_cosine": float(cross[mask].mean() / np.sqrt(v_narrow * v_wide)),
        }
    return result


def compare_rankings(forecasts, baseline, meta, r02, incumbent):
    feed, item, target = (baseline[key].to_numpy() for key in ("feed_id", "item_id", "target"))
    late = ~meta["tuning"].to_numpy()
    clusters = meta["user_cluster"].to_numpy()[late]
    gate = meta["sid_active"].to_numpy()
    metric = {}
    for name, scores in forecasts.items():
        ensemble = ordinal(feed, item, sum(ordinal(feed, item, score) for score in scores))
        mixed = ordinal(feed, item, 3 * r02 + ensemble)
        metric[name] = per_feed_ndcg(feed, target, ensemble)[1][late]
        metric[f"preserve_sid_{name}"] = np.where(gate, incumbent, per_feed_ndcg(feed, target, mixed)[1])[late]
    metric["incumbent"] = incumbent[late]
    pairs = [
        (candidate, control) for candidate in ("matched_total", "matched_each_phase")
        for control in ("narrow", "wide")
    ]
    pairs += [(f"preserve_sid_{name}", "incumbent") for name in ("matched_total", "matched_each_phase")]
    return {
        "ndcg": {name: float(values.mean()) for name, values in metric.items()},
        "comparisons": {
            f"{a}_vs_{b}": paired_bootstrap(metric[a] - metric[b], clusters) for a, b in pairs
        },
    }


def run(runs):
    baseline, meta, r02, _, incumbent, _ = load_reference(VAL, R02, SID_CACHE)
    lengths = meta["n_candidates"].to_numpy().astype(np.int64)
    starts = np.r_[0, np.cumsum(lengths[:-1])]
    early = meta["tuning"].to_numpy()
    waves = {"early": early, "late": ~early}
    drift, factors = {}, {}
    end_scores = {name: [] for name in ("narrow", "wide", "matched_total", "matched_each_phase")}
    paths = sources_for(runs)
    for seed in SEEDS:
        scores = {
            (arm, phase): load_prediction(path, baseline)["score"].to_numpy().astype(np.float64)
            for (member, arm, phase), path in paths.items() if member == seed
        }
        drift[str(seed)] = {
            f"{after}_over_{before}": compare_changes(
                scores["narrow", after] - scores["narrow", before],
                scores["wide", after] - scores["wide", before], starts, lengths, waves,
            )
            for after, before in (("P", "init"), ("R", "P"), ("R", "init"))
        }
        factors[str(seed)] = {
            phase: 1 / record["early"]["wide_over_narrow_rms"] for phase, record in drift[str(seed)].items()
        }
        scale = factors[str(seed)]
        start = scores["wide", "init"]
        end_scores["narrow"].append(scores["narrow", "R"])
        end_scores["wide"].append(scores["wide", "R"])
        end_scores["matched_total"].append(start + scale["R_over_init"] * (scores["wide", "R"] - start))
        end_scores["matched_each_phase"].append(
            start + scale["P_over_init"] * (scores["wide", "P"] - start)
            + scale["R_over_P"] * (scores["wide", "R"] - scores["wide", "P"])
        )
    return {
        "by_seed": drift,
        "exploratory_match": {
            "fit": "Unlabeled score changes on early randomized feeds",
            "evaluate": "Late randomized feeds",
            "factors": factors,
            **compare_rankings(end_scores, baseline, meta, r02, incumbent),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.runs)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

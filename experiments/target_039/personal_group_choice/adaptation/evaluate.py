"""Compare frozen randomized-adapted and production-only group choosers on the same feeds."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import digest
from experiments.target_039.personal_group_choice import evaluate as replay

HERE = Path(__file__).resolve().parent
PREDICTIONS = Path("/tmp/avito-group-choice-adapt/predictions.parquet")
DIRECT = (("signal", "prior_signal"), ("swap", "prior_swap"), ("prior_signal", "prior_swap"))
HISTORY_GAP_CHANGE = "adapted_minus_prior_signal_vs_swap"


def compare_to_prior(frozen_path, directory):
    # This calls the same official label, key, rank, candidate-set and queue checks as the first run.
    replay.evaluate(frozen_path, directory)
    report = json.loads((directory / "results.json").read_text())
    prior_path = replay.HERE / "results.json"
    prior = json.loads(prior_path.read_text())
    for shared in ("r02", "sid", "groups"):
        if report["sha256"][shared] != prior["sha256"][shared]:
            raise ValueError(f"Changed reference artifact: {shared}")

    prior_per = replay.HERE / "per_feed.parquet"
    if digest(prior_per) != prior["sha256"]["per_feed"]:
        raise ValueError("Archived per-feed file does not match the production-only report")
    old = pl.read_parquet(prior_per).sort("feed_id")
    per_path = directory / "per_feed.parquet"
    per = pl.read_parquet(per_path).sort("feed_id")
    meta = ["feed_id", "user_cluster", "tuning", "size"]
    if not per.select(meta).equals(old.select(meta)):
        raise ValueError("Old and new rankings cover different feeds, users, waves or sizes")
    for k in replay.MEASURES:
        np.testing.assert_allclose(per[f"r02_{k}"], old[f"r02_{k}"], rtol=0, atol=1e-12)
    per = per.hstack(old.select([
        pl.col(f"{arm}_{m}").alias(f"prior_{arm}_{m}")
        for arm in ("signal", "swap") for m in replay.MEASURES
    ]))
    for wave, raw_mask in (("early", per["tuning"]), ("late", ~per["tuning"])):
        current = per.filter(raw_mask)
        users = current["user_cluster"].to_numpy()
        stats = report["waves"][wave]
        for arm in ("signal", "swap"):
            stats["scores"][f"prior_{arm}"] = {}
            for m in replay.MEASURES:
                value = float(current[f"prior_{arm}_{m}"].mean())
                np.testing.assert_allclose(value, prior["waves"][wave]["scores"][arm][m], rtol=0, atol=1e-12)
                stats["scores"][f"prior_{arm}"][m] = value
        changes = stats["contrasts"]
        for a, b in DIRECT:
            changes[f"{a}_vs_{b}"] = {"metrics": {
                m: replay.deltas(current[f"{a}_{m}"].to_numpy(), current[f"{b}_{m}"].to_numpy(), users)
                for m in replay.MEASURES
            }}
        per_metric = {}
        for m in replay.MEASURES:
            adapted_gap = (current[f"signal_{m}"] - current[f"swap_{m}"]).to_numpy()
            prior_gap = (current[f"prior_signal_{m}"] - current[f"prior_swap_{m}"]).to_numpy()
            result = replay.deltas(adapted_gap, prior_gap, users)
            np.testing.assert_allclose(
                result["delta"],
                changes["signal_vs_swap"]["metrics"][m]["delta"] - changes["prior_signal_vs_prior_swap"]["metrics"][m]["delta"],
                rtol=0, atol=1e-12,
            )
            per_metric[m] = result
        changes[HISTORY_GAP_CHANGE] = {"metrics": per_metric}
    per.write_parquet(per_path, compression="zstd")
    report["comparisons_with_archived_model"] = [f"{a}_vs_{b}" for a, b in DIRECT] + [HISTORY_GAP_CHANGE]
    report["history_gap_change"] = "(adapted own - adapted swapped) - (production-only own - production-only swapped), paired per feed."
    report["population_note"] = "Both held waves have been used for prior experiments. Intervals condition on fixed predictions, users and observed time periods."
    report["sha256"].update(
        per_feed=digest(per_path), archived_results=digest(prior_path), archived_per_feed=digest(prior_per),
        archived_predictions=prior["sha256"]["predictions"], adaptation_evaluator=digest(__file__),
    )
    (directory / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def evaluate(frozen_path, output, expected_hash=None):
    initial_hash = digest(frozen_path)
    if expected_hash is not None and initial_hash != expected_hash:
        raise ValueError("Prediction hash differs from the supplied freeze")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        staged = Path(temporary)
        report = compare_to_prior(frozen_path, staged)
        if initial_hash != report["sha256"]["predictions"] or digest(frozen_path) != initial_hash:
            raise ValueError("Frozen predictions changed during replay")
        for name in ("per_feed.parquet", "results.json"):
            (staged / name).replace(output / name)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=PREDICTIONS)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    data = evaluate(args.predictions, args.output, args.sha256)
    for name, wave in data["waves"].items():
        print(name, wave["scores"], flush=True)

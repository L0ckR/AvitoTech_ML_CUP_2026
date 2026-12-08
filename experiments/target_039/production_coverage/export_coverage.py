"""Export the fixed 25% coverage blend while preserving deployed SID test scores."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from evaluate import write_submission
from experiments.neural_fulltrain_20261117.compare import KEYS, checked_scores, digest, independent_ensemble, ordinal

SEEDS = (666, 42)
R02_TEST_SHA256 = "d3839fb9d655535c729795747b31629105a008d184b42ee70ab695d791a191d5"
SID_TEST_SHA256 = "803f79d578fbfaf2535b581ecb03ba973b01eb52a8c598fa0f3caddd4cf07e55"
SUBMISSION_SCHEMA = {"feed_id": pl.Int32, "item_id": pl.Int32, "score": pl.Float32}


def export_submission(template, r02, sid, seed_scores, destination):
    """Export both seeded predictions with the same ordinal rule as full_compare."""
    template, r02, sid, destination = map(Path, (template, r02, sid, destination))
    if set(seed_scores) != set(SEEDS):
        raise ValueError("Supply test predictions for both fixed coverage seeds")
    seeds = [Path(seed_scores[seed]) for seed in SEEDS]
    if destination.resolve() in {p.resolve() for p in (template, r02, sid, *seeds)}:
        raise ValueError("Use a separate destination to preserve the source artifacts")
    reference_hashes = {"r02": digest(r02), "sid": digest(sid)}
    if reference_hashes != {"r02": R02_TEST_SHA256, "sid": SID_TEST_SHA256}:
        raise ValueError("Expected the original r02 and deployed SID test artifacts")

    official = pl.read_parquet(template, columns=KEYS).with_columns(pl.col(KEYS).cast(pl.Int64)).sort(KEYS)
    feed, item = (official[key].to_numpy() for key in KEYS)
    groups, widths = np.unique(feed, return_counts=True)
    if (len(official), len(groups)) != (2_904_806, 28_595):
        raise ValueError("Unexpected official test scope")
    protected = (51 <= widths) & (widths <= 119)
    gate = np.repeat(protected, widths)
    if (int(protected.sum()), int(gate.sum())) != (7_704, 624_449):
        raise ValueError("The SID gate does not cover its deployed test roster")

    baseline, incumbent = (checked_scores(path, official) for path in (r02, sid))
    frames = [checked_scores(path, official) for path in seeds]
    if any(not frame["score"].is_finite().all() for frame in frames):
        raise ValueError("Seed scores must remain finite after conversion to float32")
    baseline_ranks = ordinal(feed, item, baseline["score"].to_numpy())
    candidate_ranks = independent_ensemble(frames)
    combined = ordinal(feed, item, 3 * baseline_ranks + candidate_ranks)
    deployed = incumbent["score"].to_numpy()
    scores = np.where(gate, deployed, combined)
    predictions = official.with_columns(pl.Series("score", scores))

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".coverage-export-", dir=destination.parent) as scratch:
        temporary = Path(scratch) / "submission.parquet"
        write_submission(predictions, template, temporary)
        if pl.read_parquet_schema(temporary) != SUBMISSION_SCHEMA:
            raise ValueError("Submission schema differs from the official test format")
        restored = checked_scores(temporary, official)
        readback = restored["score"].to_numpy()
        np.testing.assert_array_equal(readback.view(np.uint32), scores.view(np.uint32))
        np.testing.assert_array_equal(readback[gate].view(np.uint32), deployed[gate].view(np.uint32))
        np.testing.assert_array_equal(readback[~gate], combined[~gate])
        if restored.select(pl.struct("feed_id", "score").n_unique()).item() != len(restored):
            raise ValueError("The exported test ordering has tied scores within a feed")
        temporary.replace(destination)

    return {
        "source_sha256": {
            "template": digest(template),
            **reference_hashes,
            **{f"seed_{seed}": digest(path) for seed, path in zip(SEEDS, seeds, strict=True)},
        },
        "submission_sha256": digest(destination),
        "rows": len(official),
        "feeds": len(groups),
        "sid_feeds": int(protected.sum()),
        "sid_scores_bit_exact": int(gate.sum()),
        "r02_rank_weight_outside_sid": 0.75,
        "candidate_rank_weight_outside_sid": 0.25,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--template", type=Path, required=True)
    cli.add_argument("--r02", type=Path, required=True)
    cli.add_argument("--sid", type=Path, required=True)
    cli.add_argument("--seed-666", type=Path, required=True)
    cli.add_argument("--seed-42", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--report", type=Path)
    args = cli.parse_args()
    test_inputs = (args.template, args.r02, args.sid, args.seed_666, args.seed_42)
    if args.report is not None and args.report.resolve() in {p.resolve() for p in (*test_inputs, args.output)}:
        cli.error("Write the report to a separate destination")
    result = export_submission(args.template, args.r02, args.sid, {666: args.seed_666, 42: args.seed_42}, args.output)
    encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.report is not None:
        args.report.write_text(encoded)
    print(encoded, end="")

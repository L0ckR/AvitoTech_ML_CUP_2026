"""Audit the remaining upside of a finite collection of archived rank ensembles."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.leader_pilots_20261118.assess import raw_validation
from experiments.neural_fulltrain_20261117.compare import (
    KEYS, SEEDS, checked_scores, digest, ordinal, paired_bootstrap, per_feed_ndcg,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEFAULT_ARCHIVE = Path("/tmp/avito-fulltrain/target-039-results")
DEFAULT_MAIN = Path("/tmp/avito-fulltrain/results/train-r02")
DEFAULT_RAW = Path("/tmp/avito-model-plan/real_val/impressions")
DEFAULT_TEMPLATE = Path("/tmp/avito-ml-cup-2026/neural-raw/test/sample_submission.parquet")
SID_VAL = ROOT / "solution/sid-next-item-20261118/per_feed.parquet"
INCUMBENT_RECEIPT = ROOT / "experiments/sid_next_item/segments/public-result-51-119.json"
DEPTH_RECEIPT = ROOT / "experiments/target_039/architecture/depth/public-result-long-feeds.json"
SOURCE_RUNS = {
    "depth": ("depth-039/runs/depth2", "depth-039/runs/depth4"),
    "joint": ("joint-039/runs/sequential", "joint-039/runs/interleaved"),
    "density": ("density-039-v2/runs/control", "density-039-v2/runs/density"),
    "event": (
        "late-interaction-resume-039/runs/broad", "late-interaction-resume-039/runs/conditional",
        "late-interaction-seed42-039/runs/broad", "late-interaction-seed42-039/runs/conditional",
    ),
}
TARGET = 0.39
OTHERS_WEIGHT = 0.25


def collect_ranks(expected, main, archive, labels):
    feed, item = (expected[k].to_numpy() for k in KEYS)
    filename = "validation_predictions.parquet" if labels else "submission.parquet"
    receipts = {}

    def archive_rank(name, folder):
        source = folder / filename
        score = checked_scores(source, expected, labels=labels)["score"].to_numpy()
        receipts[name] = {"path": str(source), "sha256": digest(source)}
        return ordinal(feed, item, score)

    baseline = np.mean(
        [archive_rank(f"r02/{seed}", main / f"seed-{seed}") for seed in SEEDS],
        axis=0, dtype=np.float64,
    )
    reference_path = main / ("ensemble-validation.parquet" if labels else "submission-ensemble.parquet")
    reference = checked_scores(reference_path, expected, labels=labels)["score"].to_numpy()
    np.testing.assert_array_equal(ordinal(feed, item, baseline), reference)
    receipts["r02/ensemble"] = {"path": str(reference_path), "sha256": digest(reference_path)}

    policies = {}
    families = {}
    for family, runs in SOURCE_RUNS.items():
        family_ranks = []
        for run in runs:
            ranks = archive_rank(run, archive / run)
            policies[run] = ranks
            family_ranks.append(ranks)
        families[family] = np.mean(family_ranks, axis=0, dtype=np.float64)
    policies.update({f"family/{name}": rank for name, rank in families.items()})
    policies["consensus"] = np.mean(list(families.values()), axis=0, dtype=np.float64)
    if len(policies) != 15:
        raise ValueError("The oracle collection must contain exactly fifteen policies")
    return baseline, reference, policies, receipts


def blend(expected, base, other):
    feed, item = (expected[k].to_numpy() for k in KEYS)
    return ordinal(feed, item, (1 - OTHERS_WEIGHT) * base + OTHERS_WEIGHT * other)


def validate(expected, meta, main, archive):
    feed, target = (expected[k].to_numpy() for k in ("feed_id", "target"))
    ids, widths = np.unique(feed, return_counts=True)
    if not np.array_equal(ids, meta["feed_id"]):
        raise ValueError("Validation feed metadata differs from candidate groups")

    def scores_for(ranks):
        score_ids, scores = per_feed_ndcg(feed, target, ranks)
        if not np.array_equal(score_ids, ids):
            raise ValueError("NDCG feed keys differ from the official sample")
        return scores

    base, reference, policies, receipts = collect_ranks(expected, main, archive, labels=True)
    r02 = scores_for(reference)
    sid = pl.read_parquet(SID_VAL).sort("feed_id")
    np.testing.assert_array_equal(sid["feed_id"], ids)
    np.testing.assert_allclose(sid["r02"], r02, rtol=0, atol=1e-12)
    sid_active = (widths >= 51) & (widths <= 119)
    incumbent = np.where(sid_active, sid["deployment_behavioral"], r02)
    outcomes = {name: scores_for(blend(expected, base, ranks)) for name, ranks in policies.items()}
    scores = outcomes["consensus"]
    depth = outcomes[SOURCE_RUNS["depth"][0]]
    oracle = np.maximum.reduce([incumbent, *outcomes.values()]) - incumbent
    routes = {"short": widths <= 50, "long": widths >= 120, "all_non_sid": ~sid_active}
    wave = meta["tuning"].to_numpy()
    users = meta["user_cluster"].to_numpy()
    timestamps = meta["timestamp"].to_numpy()

    result = {}
    for label, subset in (("early", wave), ("late", ~wave)):
        def interval(delta):
            return paired_bootstrap(delta[subset], users[subset])

        direct_delta = np.where(routes["long"], scores - depth, 0)
        result[label] = {
            "feeds": int(subset.sum()),
            "consensus_vs_incumbent": {
                name: interval(np.where(mask, scores - incumbent, 0)) for name, mask in routes.items()
            },
            "oracle_vs_incumbent": {
                name: interval(np.where(mask, oracle, 0)) for name, mask in routes.items()
            },
            "depth2_long_vs_incumbent": interval(np.where(routes["long"], depth - incumbent, 0)),
            "consensus_long_vs_depth2_long": interval(direct_delta),
        }
        long = subset & routes["long"]
        result[label]["long_delta_correlation"] = float(
            np.corrcoef((scores - incumbent)[long], (depth - incumbent)[long])[0, 1]
        )

        # Keep identical timestamps together. Four approximate quartiles are a sensitivity check.
        time = timestamps[subset]
        bins = np.digitize(time, np.quantile(time, [0.25, 0.5, 0.75]))
        long_delta = np.where(routes["long"], scores - incumbent, 0)[subset]
        result[label]["consensus_long_time_blocks"] = [
            {"feeds": int((bins == block).sum()), "delta_ndcg": float(long_delta[bins == block].mean())}
            for block in range(4)
        ]
    return {"candidate_rows": len(expected), "feeds": len(ids), "waves": result, "sources": receipts}


def load_submitted(receipt_path, expected):
    receipt = json.loads(receipt_path.read_text())
    path = ROOT / receipt["local_artifact"]
    sha = digest(path)
    if sha != receipt["local_sha256"] or receipt["status"] != "Success":
        raise ValueError(f"Existing ODS artifact or status differs from {receipt_path}")
    scores = checked_scores(path, expected)["score"].to_numpy()
    return scores, {"path": str(path), "sha256": sha, "public_ndcg": float(receipt["public_ndcg"])}


def validate_test(template, main, archive):
    expected = pl.read_parquet(template, columns=KEYS).with_columns(pl.col(KEYS).cast(pl.Int64)).sort(KEYS)
    if len(expected) != 2_904_806 or expected["feed_id"].n_unique() != 28_595:
        raise ValueError("Official test template coverage changed")
    if expected.select(pl.struct(KEYS).n_unique()).item() != len(expected):
        raise ValueError("Duplicate official test template keys")
    if any(expected.null_count().row(0)):
        raise ValueError("Null official test template keys")
    base, _, policies, receipts = collect_ranks(expected, main, archive, labels=False)
    incumbent, current = load_submitted(INCUMBENT_RECEIPT, expected)
    depth2, prior = load_submitted(DEPTH_RECEIPT, expected)
    _, sizes = np.unique(expected["feed_id"], return_counts=True)
    long = sizes >= 120
    if long.sum() != 9_559:
        raise ValueError("Official long-feed coverage changed")
    long_rows = np.repeat(long, sizes)
    matched = np.where(long_rows, blend(expected, base, policies[SOURCE_RUNS["depth"][0]]), incumbent)
    np.testing.assert_array_equal(matched, depth2)
    consensus = np.where(long_rows, blend(expected, base, policies["consensus"]), incumbent)
    width = np.repeat(sizes, sizes)
    first_consensus, first_incumbent, first_depth2 = (
        np.flatnonzero(ranks == width) for ranks in (consensus, incumbent, depth2)
    )
    if not (len(first_consensus) == len(first_incumbent) == len(first_depth2) == len(sizes)):
        raise ValueError("Expected one uniquely first candidate per test feed")
    return {
        "candidate_rows": len(expected), "feeds": len(sizes), "long_feeds": int(long.sum()),
        "long_candidate_rows": int(long_rows.sum()), "template_sha256": digest(template),
        "incumbent": current, "depth2_long": prior, "sources": receipts,
        "consensus_vs_incumbent": {
            "changed_ranks": int((consensus != incumbent).sum()),
            "changed_first_items": int((first_consensus != first_incumbent).sum()),
        },
        "consensus_vs_depth2_long": {
            "changed_ranks": int((consensus != depth2).sum()),
            "changed_first_items": int((first_consensus != first_depth2).sum()),
        },
        "exported": False,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    cli.add_argument("--main", type=Path, default=DEFAULT_MAIN)
    cli.add_argument("--raw-val", type=Path, default=DEFAULT_RAW)
    cli.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    expected, meta = raw_validation(args.raw_val)
    held = validate(expected, meta, args.main, args.archive)
    test = validate_test(args.template, args.main, args.archive)
    report = {
        "protocol_sha256": digest(HERE / "protocol.json"), "target_public_ndcg": TARGET,
        "gap_to_target": TARGET - test["incumbent"]["public_ndcg"],
        "held": held, "test_prediction_checks": test,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

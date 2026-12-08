"""Export the length-gated r02 ensemble in the official candidate order."""
import argparse
import json
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from evaluate import write_submission
from experiments.neural_fulltrain_20261117.compare import digest


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
KEYS = ["feed_id", "item_id"]
SCHEMA = {"feed_id": pl.Int32, "item_id": pl.Int32, "score": pl.Float32}
TEMPLATE = Path("/tmp/avito-ml-cup-2026/neural-raw/test/sample_submission.parquet")
LONG = Path("/mnt/c/Users/doly2/AppData/Local/Temp/avito-position-refit-20261120/gate120/selected-test-120plus.parquet")
OUT = Path("/mnt/c/Users/doly2/Downloads/submission-r02-selected-120plus-preserve-best.parquet")
ARCHIVE = ROOT / "solution/r02-selected-120plus" / OUT.name
PUBLIC_RESULT = ROOT / "experiments/target_039/full_randomized_refit/public-result.json"


def check_ranks(table):
    if table.schema != SCHEMA or table.null_count().to_numpy().any() or not table["score"].is_finite().all():
        raise ValueError("Incorrect submission schema, missing keys or invalid score")
    if not (table["score"] == table["score"].floor()).all():
        raise ValueError("Expected integer ranks")
    by_feed = table.group_by("feed_id").agg(
        pl.len().alias("size"), pl.col("score").n_unique().alias("distinct"),
        pl.col("score").min().alias("low"), pl.col("score").max().alias("high"))
    if by_feed.filter((pl.col("distinct") != pl.col("size")) | (pl.col("low") != 1) |
                      (pl.col("high") != pl.col("size"))).height:
        raise ValueError("Expected a complete rank permutation in every feed")


def verify_export(path, roster, expected_short, expected_long):
    actual = pl.read_parquet(path)
    check_ranks(actual)
    if not actual.select(KEYS).equals(roster.select(KEYS)):
        raise ValueError("Submission row order differs from the official template")
    for mask, expected in ((roster["size"] < 120, expected_short), (roster["size"] >= 120, expected_long)):
        value = actual.filter(mask)["score"].to_numpy().view(np.uint32)
        np.testing.assert_array_equal(value, expected.to_numpy().view(np.uint32))


def build(long_path, expected_hash, output):
    public = json.loads(PUBLIC_RESULT.read_text())
    base_path = ROOT / public["local_artifact"]
    base_manifest = json.loads((base_path.parent / "manifest.json").read_text())
    base_hash, template_hash = digest(base_path), digest(TEMPLATE)
    if base_hash != public["local_sha256"] or template_hash != base_manifest["template_sha256"]:
        raise ValueError("Incumbent or template differs from the pinned public-result files")
    if digest(long_path) != expected_hash:
        raise ValueError("New long-feed predictions differ from the frozen inference")
    incumbent = pl.read_parquet(base_path)
    check_ranks(incumbent)
    keys = pl.read_parquet(TEMPLATE, columns=KEYS)
    if len(keys) != 2_904_806 or keys.select(pl.struct(KEYS).n_unique()).item() != len(keys):
        raise ValueError("Incomplete official template or duplicated candidate")
    if not keys.equals(incumbent.select(KEYS)):
        raise ValueError("Incumbent keys differ from official template order")

    roster = keys.with_columns(pl.len().over("feed_id").alias("size"), incumbent["score"].alias("incumbent"))
    short = roster.filter(pl.col("size") < 120)
    long = roster.filter(pl.col("size") >= 120)
    new = pl.read_parquet(long_path)
    check_ranks(new)
    if len(long) != len(new):
        raise ValueError("Incorrect long-feed row count")
    long = long.join(new, on=KEYS, how="left", validate="1:1", maintain_order="left")
    if long["score"].has_nulls():
        raise ValueError("Long-feed inference does not cover exact long-feed keys")
    pred = pl.concat([short.select(*KEYS, pl.col("incumbent").alias("score")), long.select(*KEYS, "score")])

    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        verify_export(output, roster, short["incumbent"], long["score"])
    else:
        with TemporaryDirectory(prefix=".gate120-", dir=output.parent) as tmp:
            stage = Path(tmp) / "candidate.parquet"
            write_submission(pred, TEMPLATE, stage)
            verify_export(stage, roster, short["incumbent"], long["score"])
            # A hard link on the same filesystem publishes a verified file without overwriting any existing name.
            os.link(stage, output)
    output_hash = digest(output)
    if output.resolve() != ARCHIVE.resolve():
        ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
        if not ARCHIVE.exists():
            with TemporaryDirectory(prefix=".gate120-", dir=ARCHIVE.parent) as tmp:
                stage = Path(tmp) / "verified-copy.parquet"
                copyfile(output, stage)
                if digest(stage) != output_hash:
                    raise ValueError("Archived submission copy differs from the verified output")
                os.link(stage, ARCHIVE)
        if digest(ARCHIVE) != output_hash:
            raise ValueError("Existing project archive differs from verified output")
    changed = long.filter(pl.col("score") != pl.col("incumbent"))
    sid_band = short.filter(pl.col("size") >= 51)
    movement = {}
    for k in (1, 5, 10):
        old_top = pl.col("incumbent") > pl.col("size") - k
        new_top = pl.col("score") > pl.col("size") - k
        entered = changed.filter(new_top & ~old_top)
        movement[f"top{k}"] = {
            "changed_membership_feeds": entered["feed_id"].n_unique(),
            "changed_order_feeds": changed.filter(new_top | old_top)["feed_id"].n_unique(),
            "entries": len(entered),
        }
    record = {
        "file": str(output.resolve()), "project_copy": str(ARCHIVE.relative_to(ROOT)),
        "file_bytes": output.stat().st_size, "sha256": output_hash,
        "incumbent": str(base_path.relative_to(ROOT)), "incumbent_sha256": base_hash,
        "incumbent_public_ndcg": public["public_ndcg"], "public_ndcg": None, "template_sha256": template_hash,
        "long_inference": str(long_path.resolve()), "long_inference_sha256": expected_hash,
        "gate": "Use the selected three-seed ranks for complete feeds of at least 120 candidates. Keep incumbent scores below 120.",
        "schema": {key: str(dtype) for key, dtype in SCHEMA.items()},
        "rows": len(keys), "feeds": roster["feed_id"].n_unique(),
        "short_feeds": short["feed_id"].n_unique(), "bit_identical_short_rows": len(short),
        "preserved_sid_51_119_feeds": sid_band["feed_id"].n_unique(), "preserved_sid_51_119_rows": len(sid_band),
        "long_feeds": long["feed_id"].n_unique(), "bit_identical_to_long_inference_rows": len(long),
        "exactly_120_feeds": long.filter(pl.col("size") == 120)["feed_id"].n_unique(),
        "rows_different_from_incumbent": len(changed), "feeds_different_from_incumbent": changed["feed_id"].n_unique(),
        "movement_vs_incumbent": movement, "template_order_exact": True, "permutation_per_feed": True,
    }
    report = HERE / "submission.json"
    stage = report.with_suffix(".partial")
    stage.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    stage.replace(report)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long", type=Path, default=LONG)
    parser.add_argument("--long-sha256")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    sha = args.long_sha256 or json.loads((HERE / "prediction.json").read_text())["output_sha256"]
    print(json.dumps(build(args.long, sha, args.output), indent=2))

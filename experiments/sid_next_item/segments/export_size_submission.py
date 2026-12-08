"""Export the SID blend for feeds with 51 to 119 candidates."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from evaluate import write_submission

KEYS = ["feed_id", "item_id"]
SOLUTION = ROOT / "solution"
SID = SOLUTION / "sid-next-item-20261118"
BASE = SOLUTION / "history-neural-fulltrain-r02/submission-ensemble.parquet"
BLEND = SID / "submission-sid-next-r02.parquet"
NAME = "submission-sid-next-r02-51-119.parquet"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(template, output):
    report = json.loads((SID / "report.json").read_text())
    sources = {"r02": sha256(BASE), "sid_blend": sha256(BLEND)}
    if sources != {
        "r02": report["r02_sha256"]["submission-ensemble.parquet"],
        "sid_blend": report["test"]["candidate_sha256"],
    }:
        raise ValueError("Archived r02 or SID blend hash changed")

    original = pl.read_parquet(BASE).sort(KEYS)
    blended = pl.read_parquet(BLEND).sort(KEYS)
    if not original.select(KEYS).equals(blended.select(KEYS)):
        raise ValueError("The two source submissions have different candidate keys")
    feeds = original.group_by("feed_id").len()
    selected = feeds.filter(pl.col("len").is_between(51, 119))
    expected = json.loads((HERE / "policy-results.json").read_text())["policies"][
        "slate_51_to_119"
    ]["test_feeds"]
    if selected.height != expected:
        raise ValueError("Coverage differs from the validated size rule")
    predictions = (
        original.with_columns(
            pl.col("feed_id").is_in(selected["feed_id"].implode()).alias("use_sid"),
            blended["score"].alias("sid_score"),
        )
        .with_columns(
            pl.when("use_sid").then("sid_score").otherwise("score").alias("score")
        )
        .select(*KEYS, "score")
    )

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as folder:
        candidate = Path(folder) / NAME
        write_submission(predictions, template, candidate)
        reread = pl.read_parquet(candidate).sort(KEYS)
        if not reread.equals(predictions):
            raise ValueError("Export changed a candidate key or rank")
        changed = reread.filter(pl.col("score") != original["score"])[
            "feed_id"
        ].n_unique()
        manifest = {
            "status": "experimental",
            "file": NAME,
            "candidate_counts_inclusive": [51, 119],
            "sid_share_in_selected_feeds": 0.25,
            "candidate_rows": reread.height,
            "feeds": feeds.height,
            "selected_feeds": selected.height,
            "feeds_with_changed_order": changed,
            "source_sha256": sources,
            "sha256": sha256(candidate),
        }
        (Path(folder) / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )
        candidate.replace(output / NAME)
        (Path(folder) / "manifest.json").replace(output / "manifest.json")
    print(json.dumps(manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--template",
        type=Path,
        default=Path(
            "/tmp/avito-ml-cup-2026/neural-raw/test/sample_submission.parquet"
        ),
    )
    parser.add_argument("--output", type=Path, default=SID / "segments/51-119")
    args = parser.parse_args()
    export(args.template, args.output)

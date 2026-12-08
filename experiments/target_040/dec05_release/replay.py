"""Rebuild the December 5 submissions from frozen member scores and verify their published hashes."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from ..dec04_ensemble import mixer
from ..dec05_history_choice import evaluate
from ..fdx_pilot import blend
from ..fdx_transfer import external_mix
from ..fdx_transfer.release20 import checked, read_json

PUBLISHED = {
    "strict": {
        "file": "submission-strict20.parquet",
        "sha256": "d157c3d81880f825f928e8b4985d89a76138ffa86abff7b896cd0ba908bc3895",
        "all": 0.38577621735275675,
        "late": 0.3877415506022318,
    },
    "cohort": {
        "file": "submission-strict20-uniform.parquet",
        "sha256": "1bc7c3e9166bd1da756098a68ffef768614943bc5212c896c7b93aee64c23f5a",
        "all": 0.38595891473824556,
        "late": 0.3877965496463071,
    },
    "historical": {
        "file": "submission-historical.parquet",
        "sha256": "c2fc0fda1f0be83bd03a5489b11c8577058ab4e47167ea5dae637fc9898529af",
        "all": 0.3964476498421286,
        "late": 0.397448142359056,
    },
    "external": {
        "file": "submission-leader80-e15510-e125b10.parquet",
        "sha256": "d34c0c932dd6eefd19949ab31ceb8ef88c8aa5128b1defb3be8a13e786db2d91",
    },
}
SCORER_SHA = "f4d726d406abaff73ec90d3d7579d4132cea1c103465b4d85cc44973875a82ec"
TEMPLATE_SHA = "7837aabc8084c244c30c3da6ed28fdd666fda5ea6ae19075c00bb4204de7b53c"


def selected(path, name, arm, weight):
    report = read_json(path / "results.json")
    r = report["blends"][name]
    win = r["arms"][r["selected"]]
    if report["organizer"] != SCORER_SHA or report["selected_on_early_feeds"] != 2069:
        raise ValueError(
            f"The validation scorer or selection sample for {name} has changed"
        )
    if r["selected"] != arm or win["weight"] != weight:
        raise ValueError(f"The selection for {name} has changed")
    return {
        "member": arm,
        "weight": weight,
        "score_on_2069_early": win["early"],
        "all": win["oof"],
        "late": win["temporal"],
        "all_vs_anchor": win["oof_vs_anchor"],
        "late_vs_anchor": win["temporal_vs_anchor"],
        "organizer_sha256": report["organizer"],
        "submission": r["submission"],
    }


def verify_parquet(file, expected, keys):
    checked(file, expected)
    p = pl.read_parquet(file)
    if (
        p.columns != ["feed_id", "item_id", "score"]
        or p.dtypes != [pl.Int32, pl.Int32, pl.Float32]
        or not p.select("feed_id", "item_id").equals(keys)
        or p["score"].null_count() > 0
        or not p["score"].is_finite().all()
    ):
        raise ValueError(f"Invalid template order, types, or scores in {file}")
    return {
        "file": file.name,
        "sha256": expected,
        "rows": p.height,
        "feeds": keys["feed_id"].n_unique(),
        "ordered_template_keys": True,
        "all_scores_finite": True,
    }


def main(args):
    dest = args.output.resolve()
    dest.mkdir(exist_ok=True, parents=True)
    template = checked(blend.TEMPLATE, TEMPLATE_SHA)
    keys = pl.read_parquet(template, columns=["feed_id", "item_id"])
    assert (
        keys.height == 2904806
        and keys.n_unique() == keys.height
        and keys["feed_id"].n_unique() == 28595
    )
    published = {}
    checkpoints = {}
    external = None
    with TemporaryDirectory(prefix="dec05-release-", dir=mixer.HOST) as tmp:
        work = Path(tmp)
        hm = work / "historical-mixer"
        grad = work / "gradient"
        native = work / "native"
        mixer.run("historical", output=hm)
        mix = read_json(hm / "metrics.json")
        np.testing.assert_allclose(
            mix["oof"]["all"], 0.3962142476486379, atol=1.0e-10, rtol=0.0
        )
        assert (
            mix["weights"] == {"stack": 0.4, "adapted": 0.3, "external_proxy": 0.3}
            and mix["transform"] == "probit"
            and mix["official_sha256"] == SCORER_SHA
        )
        evaluate.run(
            "gradient",
            output=grad,
            anchor_files={
                "historical": {
                    "oof": hm / "oof-val.npy",
                    "temporal": hm / "temporal-val.npy",
                    "test": hm / "test.npy",
                }
            },
        )
        checkpoints["strict_first_blend"] = selected(
            grad, "strict_competitors", "uniform", 0.15
        )
        checkpoints["historical"] = selected(grad, "historical", "align", 0.075)
        gradient_parents = {
            name: {
                stage: grad / f"{prefix}-{stage}.npy"
                for stage in ("oof", "temporal", "test")
            }
            for name, prefix in (
                ("strict_gradient", "strict_competitors"),
                ("historical_gradient", "historical"),
            )
        }
        evaluate.run(
            "first_large",
            output=native,
            anchor_files=gradient_parents,
        )
        checkpoints["strict"] = selected(native, "strict_gradient", "rich", 0.15)
        paths = {
            tag: Path(checkpoints[tag]["submission"]["file"])
            for tag in ("strict", "historical")
        }
        if args.cohort:
            cohort = work / "cohort"
            evaluate.run("cohorts", output=cohort, anchor_files=gradient_parents)
            checkpoints["cohort"] = selected(cohort, "strict_gradient", "uniform", 0.15)
            paths["cohort"] = Path(checkpoints["cohort"]["submission"]["file"])
        for tag, file in paths.items():
            record = checkpoints[tag]
            want = PUBLISHED[tag]
            np.testing.assert_allclose(
                [record["all"], record["late"]],
                [want["all"], want["late"]],
                atol=1.0e-10,
                rtol=0.0,
            )
            checked(file, want["sha256"])
        if args.external:
            previous = read_json(external_mix.HERE / "external-20pct/comparison.json")[
                "parents"
            ]
            donors = [
                checked(
                    override or Path(previous[key]["file"]), previous[key]["sha256"]
                )
                for key, override in [("E155", args.e155), ("E125b", args.e125b)]
            ]
            # The archived rank blend used two Polars threads for Parquet row-group encoding.
            # The strict and historical parents used one. Polars fixes its pool size at import.
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    external_mix.__name__,
                    "--leader",
                    str(paths["historical"]),
                    "--e155",
                    str(donors[0]),
                    "--e125b",
                    str(donors[1]),
                    "--output",
                    str(work / "external"),
                    "--weights",
                    "80",
                    "10",
                    "10",
                ],
                check=True,
                env={**os.environ, "POLARS_MAX_THREADS": "2"},
            )
            external = read_json(work / "external" / "comparison.json")
            paths["external"] = work / "external" / external["submission"]
        # Only publish after all selected outputs match the pinned competition-template files.
        for tag, file in paths.items():
            published[tag] = verify_parquet(file, PUBLISHED[tag]["sha256"], keys)
        with TemporaryDirectory(prefix=".publish-", dir=dest) as stage:
            staging = Path(stage)
            for tag, file in paths.items():
                name = PUBLISHED[tag]["file"]
                published[tag]["file"] = name
                if (dest / name).is_file() and blend.sha256(dest / name) == PUBLISHED[
                    tag
                ]["sha256"]:
                    continue
                copyfile(file, staging / name)
                checked(staging / name, PUBLISHED[tag]["sha256"])
            for record in checkpoints.values():
                file = Path(record.pop("submission")["file"])
                record["stage_parquet_sha256"] = blend.sha256(file)
            receipt = {
                "scorer_sha256": mix["official_sha256"],
                "validation_feeds": 14423,
                "early_feeds": 2069,
                "late_feeds": 4811,
                "validation_rows": 1389971,
                "template_sha256": blend.sha256(template),
                "mixer": {
                    "weights": mix["weights"],
                    "transform": mix["transform"],
                    "all": mix["oof"]["all"],
                    "late": mix["temporal"]["late"],
                },
                "stages": checkpoints,
                "files": published,
            }
            if external:
                receipt["external"] = {
                    "weights": external["weights_percent"],
                    "parent_sha256": {
                        k: v["sha256"] for k, v in external["parents"].items()
                    },
                    "changes_vs_leader": external["changes_vs_leader"],
                    "validation_ndcg": None,
                    "public_ndcg": None,
                }
            (staging / "receipt.json").write_text(
                json.dumps(receipt, indent=2, allow_nan=False) + "\n"
            )
            for file in staging.glob("*.parquet"):
                file.replace(dest / file.name)
            (staging / "receipt.json").replace(dest / "receipt.json")
    print(
        json.dumps(
            {tag: str(dest / rec["file"]) for tag, rec in published.items()}, indent=2
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=mixer.HOST / "dec05_release")
    p.add_argument(
        "--cohort",
        action="store_true",
        help="Also rebuild the 160k uniform-cohort strict candidate",
    )
    p.add_argument(
        "--external",
        action="store_true",
        help="Also reconstruct the frozen 80/10/10 test-rank blend",
    )
    p.add_argument("--e155", type=Path, help="Path to original E155.parquet")
    p.add_argument("--e125b", type=Path, help="Path to original E125b.parquet")
    args = p.parse_args()
    if (args.e155 or args.e125b) and not args.external:
        p.error("--e155 and --e125b are used with --external")
    main(args)

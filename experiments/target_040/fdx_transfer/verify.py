"""Verify paired scores, raw validation labels, and a persisted competition submission."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from neural_prepare import write_json
from .. import validation
from ..fdx16p20.configure import CACHE
from ..fdx16p20.storage import digest


KEYS = validation.KEYS
RAW = CACHE / "raw" / "competition"
OFFICIAL_ZIP = CACHE / "baseline.zip"
SUBMISSION_SCHEMA = {"feed_id": pl.Int32, "item_id": pl.Int32, "score": pl.Float32}
TEMPORAL = {"early": validation.EXPECTED["early"], "late": validation.EXPECTED["late"]}
TEMPORAL["held"] = tuple(sum(counts) for counts in zip(*TEMPORAL.values(), strict=True))


def prediction_columns(path, names):
    frame = pl.read_parquet(path, columns=[*KEYS, *names])
    if not all(frame.schema[k].is_integer() for k in KEYS):
        raise ValueError(f"Expected integer keys in {path}")
    if not all(frame.schema[k].is_numeric() for k in names):
        raise ValueError(f"Expected numeric scores in {path}")
    frame = frame.with_columns(pl.col(KEYS).cast(pl.Int32), pl.col(list(names)).cast(pl.Float32))
    if frame.null_count().to_numpy().any() or not all(frame[name].is_finite().all() for name in names):
        raise ValueError(f"Missing key or nonfinite Float32 score in {path}")
    return frame


def compare_bits(observed, expected):
    np.testing.assert_array_equal(observed.to_numpy().view(np.uint32), expected.to_numpy().view(np.uint32))


def roster(frame, raw):
    labels = validation.read_labels(raw).with_columns(pl.col(KEYS).cast(pl.Int32))
    if not labels["target"].is_in([0, 1]).all():
        raise ValueError("The official labels must be binary")
    if len(frame) == TEMPORAL["held"][1]:
        labels = labels.filter(pl.col("timestamp") > validation.FIT_END)
        scope = "held"
    elif len(frame) == validation.EXPECTED["all"][1]:
        scope = "all"
    else:
        raise ValueError("Prediction rows must cover the two complete held waves or all of official val")
    if len(labels) != len(frame):
        raise ValueError("Raw validation and score rosters differ")
    joined = labels.join(frame, on=KEYS, how="left", validate="1:1", maintain_order="left")
    if joined.null_count().to_numpy().any():
        raise ValueError("Predictions do not match the official candidate keys")
    timestamp = pl.col("timestamp")
    waves = {
        "early": joined.filter((timestamp > validation.FIT_END) & (timestamp <= validation.TUNE_END)),
        "late": joined.filter(timestamp > validation.TUNE_END),
        "held": joined.filter(timestamp > validation.FIT_END),
    }
    expected = dict(TEMPORAL)
    if scope == "all":
        waves["all"] = joined
        expected["all"] = validation.EXPECTED["all"]
    for wave, panel in waves.items():
        if (panel["feed_id"].n_unique(), len(panel)) != expected[wave]:
            raise ValueError(f"Unexpected raw validation roster for {wave}")
    return scope, waves


def report_wave(report, wave):
    if not report:
        return None
    key = "both" if wave == "held" and "held" not in report["waves"] else wave
    return report["waves"].get(key)


def report_score(name, expected, chosen):
    if name != "score" or name in expected["ndcg"]:
        return name
    return "selected" if "selected" in expected["ndcg"] else chosen


def verify_val(path, raw, scorer, pairs, report):
    sha = digest(path)
    if report:
        expected_sha = report.get("validation_sha256") or report.get("val_sha256")
        if expected_sha and sha != expected_sha:
            raise ValueError("Validation forecast differs from the training report")
    names = list(dict.fromkeys(name for pair in pairs for name in pair))
    chosen = report.get("chosen") if report else None
    aliases = {} if not chosen else {"score": chosen}
    columns = list(dict.fromkeys([*names, *(aliases[name] for name in names if name in aliases)]))
    schema = pl.read_parquet_schema(path)
    # Older OOF files stored the selected arm only, named score in the Parquet.
    frame = prediction_columns(path, [name for name in columns if name in names or name in schema])
    if "score" in names and chosen and chosen in frame.columns:
        compare_bits(frame["score"], frame[chosen])
    scope, panels = roster(frame, raw)
    waves = {}
    for wave, panel in panels.items():
        official = {
            name: scorer(panel.select("feed_id", "target", pl.col(name).alias("score"))) for name in names
        }
        expected = report_wave(report, wave)
        if report and wave in ("early", "late") and not expected:
            raise ValueError(f"Training report is missing the {wave} wave")
        if expected:
            for name in names:
                result = official[name]
                if result["groups"] != expected["feeds"] or result["rows"] != len(panel):
                    raise ValueError(f"Training report and official roster differ for {wave}")
                key = report_score(name, expected, chosen)
                np.testing.assert_allclose(result["ndcg"], expected["ndcg"][key], atol=1e-10, rtol=0)
        deltas = {}
        for old, new in pairs:
            key = f"{new}_minus_{old}"
            delta = official[new]["ndcg"] - official[old]["ndcg"]
            if expected:
                previous = report_score(old, expected, chosen)
                current = report_score(new, expected, chosen)
                reported = expected.get("paired", {})
                recorded = reported.get(f"{current}_minus_{previous}")
                if recorded is None and previous == "control":
                    recorded = reported if current == "selected" and "delta" in reported else reported.get(current)
                if recorded is not None and "delta" in recorded:
                    np.testing.assert_allclose(delta, recorded["delta"], atol=1e-10, rtol=0)
            deltas[key] = delta
        waves[wave] = {"scores": official, "paired_delta_ndcg": deltas,
                       "training_report_checked": expected is not None}
    return {"file": str(path.resolve()), "sha256": sha, "scope": scope, "waves": waves}


def verify_submission(path, template, raw_scores, score_column, expected_sha=None):
    signature = digest(path)
    if expected_sha and signature != expected_sha:
        raise ValueError("Submission differs from the expected SHA-256")
    frame = pl.read_parquet(path)
    keys = pl.read_parquet(template, columns=KEYS)
    if (frame.schema != SUBMISSION_SCHEMA or not frame.select(KEYS).equals(keys)
            or frame.null_count().to_numpy().any() or not frame["score"].is_finite().all()
            or len(frame) != 2_904_806 or keys["feed_id"].n_unique() != 28_595
            or keys.n_unique() != len(keys)):
        raise ValueError("Saved submission differs from the original sample template")
    proof = {"file": str(path.resolve()), "sha256": signature, "rows": len(frame), "feeds": 28_595,
             "template": str(template.resolve()), "template_sha256": digest(template),
             "template_order_verified": True, "score_bits_verified": False}
    if raw_scores:
        if raw_scores.samefile(path):
            raise ValueError("A bitwise check needs a separate keyed forecast artifact")
        if pl.read_parquet_schema(raw_scores).get(score_column) != pl.Float32:
            raise ValueError("The raw test score column must also be Float32 for a bitwise check")
        raw = prediction_columns(raw_scores, [score_column])
        aligned = keys.join(raw, on=KEYS, how="left", validate="1:1", maintain_order="left")
        if len(raw) != len(frame) or aligned[score_column].null_count():
            raise ValueError("Raw test forecasts differ from template keys")
        compare_bits(frame["score"], aligned[score_column])
        proof.update(score_bits_verified=True, raw_prediction_path=str(raw_scores.resolve()),
                     raw_prediction_sha256=digest(raw_scores), raw_score_column=score_column)
    return proof


def paired_names(value):
    names = value.split("=")
    if len(names) != 2 or not all(names) or names[0] == names[1] or set(names) & {*KEYS, "target", "timestamp"}:
        raise argparse.ArgumentTypeError("Pairs must be two distinct score columns: BASELINE=CANDIDATE")
    return tuple(names)


def run(args):
    scorer, signature = validation.organizer_scorer(args.official_zip)
    payload = args.report.read_bytes() if args.report else None
    report = json.loads(payload) if payload is not None else None
    result = {"organizer_scorer_sha256": signature,
              "training_report_sha256": hashlib.sha256(payload).hexdigest() if payload is not None else None,
              "validation": verify_val(args.val, args.raw, scorer, args.pair, report)}
    if args.submission:
        recorded = (report or {}).get("test_files", {})
        expected_sha = args.expected_test_sha or next(
            (entry["sha256"] for entry in recorded.values() if Path(entry["path"]).name == args.submission.name), None,
        )
        if report and report.get("submit_file") and Path(report["submit_file"]).name == args.submission.name:
            expected_sha = expected_sha or report.get("submission_sha256")
        if args.test_predictions and report and report.get("raw_test_sha256"):
            if digest(args.test_predictions) != report["raw_test_sha256"]:
                raise ValueError("Raw test forecasts differ from the training report")
        template = args.template or args.raw / "sample_submission.parquet"
        result["submission"] = verify_submission(args.submission, template, args.test_predictions,
                                               args.test_score, expected_sha)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print(args.out.resolve(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val", required=True, type=Path, help="Keyed validation comparisons in one Parquet file")
    parser.add_argument("--pair", required=True, type=paired_names, action="append", metavar="BASELINE=CANDIDATE")
    parser.add_argument("--report", type=Path, help="Training report with expected NDCG and prediction checksums")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--raw", default=RAW, type=Path)
    parser.add_argument("--official-zip", default=OFFICIAL_ZIP, type=Path)
    parser.add_argument("--template", type=Path)
    parser.add_argument("--submission", type=Path)
    parser.add_argument("--expected-test-sha")
    parser.add_argument("--test-predictions", type=Path, help="Optional independent keyed test predictions before writing")
    parser.add_argument("--test-score", default="score")
    args = parser.parse_args()
    if (args.test_predictions or args.expected_test_sha) and not args.submission:
        parser.error("--test-predictions and --expected-test-sha require --submission")
    run(args)


if __name__ == "__main__":
    main()

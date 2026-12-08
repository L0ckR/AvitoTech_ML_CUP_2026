"""Verify FDX pilot reports and parquet files against the competition data."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from avito_ranker.ensemble.feeds import FeedIndex

from neural_prepare import write_json
from .. import validation
from . import blend


KEYS = validation.KEYS
RAW = blend.CACHE / "raw" / "competition"
OFFICIAL_ZIP = blend.CACHE / "baseline.zip"
SCHEMA = {"feed_id": pl.Int32, "item_id": pl.Int32, "score": pl.Float32}


def array_sha256(array, dtype):
    return hashlib.sha256(np.asarray(array, dtype=dtype).tobytes()).hexdigest()


def source_scores(report, name, split, alignment, args):
    parent = alignment[split]["models"].get(name)
    signature = report["prediction_sha256"][name][split]
    if parent and signature != parent["aligned_sha256"]:
        raise ValueError(f"{split} parent checksum changed for {name}")
    scores, _ = blend.load_scores(
        args.parents if parent else args.output,
        name, split, alignment[split]["rows"], expected_sha=signature,
    )
    return scores


def replay(report, split, alignment, table, row_feeds, keys, args):
    """Rebuild the reported scoring recipes from their checksummed source logits."""
    scores = {
        name: source_scores(report, name, split, alignment, args)
        for name, hashes in report["prediction_sha256"].items()
        if split in hashes
    }
    index = FeedIndex.from_table(table)
    item_ids = keys[:, 1]
    for name, members in report["fixed_train_only_blends"].items():
        scores[name] = blend.half_z_mix(scores, members, index, row_feeds, item_ids)
    for name, recipe in report["fixed_temporal_blends"].items():
        if recipe["adapted_weight"] != 0.5:
            raise ValueError(f"Different temporal mix weight for {name}")
        members = recipe["base"], recipe["adapted"]
        scores[name] = blend.half_z_mix(scores, members, index, row_feeds, item_ids)

    if branches := report.get("final_student_branches"):
        scores["fdx-final"] = blend.student_ensemble(scores, branches, index, row_feeds, item_ids)

    choice = report["selected"]
    pilot, weight = choice["pilot"], choice["pilot_weight"]
    anchor = scores[choice["anchor"]]
    scores["selected"] = anchor
    if pilot is not None:
        pilot_rank = blend.midrank(scores[pilot], row_feeds)
        scores["selected"] = blend.rank_mix(
            weight, anchor, blend.midrank(anchor, row_feeds), pilot_rank, index, row_feeds, item_ids,
        )
        if split == "test":
            public = scores[report["test_only_public_parent"]["name"]]
            scores["exploratory_public_best_blend"] = blend.rank_mix(
                weight, public, blend.midrank(public, row_feeds), pilot_rank, index, row_feeds, item_ids,
            )
    elif weight != 0:
        raise ValueError("A zero-pilot selection must have zero pilot weight")
    scores["standalone_pilot"] = scores[report["best_standalone_pilot"]]
    return scores


def validation_frame(args, table, row_feeds, keys):
    flat = pl.DataFrame({"feed_id": keys[:, 0], "item_id": keys[:, 1]})
    raw = validation.read_labels(args.raw).with_columns(pl.col(KEYS).cast(pl.Int32))
    if raw.height != flat.height:
        raise ValueError("Official validation and flat keys have different row counts")
    joined = flat.join(raw, on=KEYS, how="left", validate="1:1", maintain_order="left")
    if joined.null_count().to_numpy().any() or not joined["target"].is_in([0, 1]).all():
        raise ValueError("Official validation keys or binary labels differ")
    labels = np.load(args.flat / "val" / "cand_target.npy", allow_pickle=False)
    timestamps = table["timestamp"].to_numpy()
    np.testing.assert_array_equal(joined["target"].to_numpy(), labels)
    np.testing.assert_array_equal(joined["timestamp"].to_numpy(), timestamps[row_feeds])
    return joined.select("feed_id", "target")


def official_metrics(report, scores, labeled, masks, row_feeds, scorer, names):
    result = {}
    for name in sorted(names):
        if name not in scores:
            raise ValueError(f"No recorded validation scores for {name}")
        frame = labeled.with_columns(pl.Series("score", scores[name], dtype=pl.Float32))
        checks = {}
        for wave, mask in masks.items():
            recorded = report["waves"][wave]
            if name not in recorded["ndcg"]:
                continue
            official = scorer(frame.filter(mask[row_feeds]))
            if (official["rows"], official["groups"]) != (recorded["rows"], recorded["feeds"]):
                raise ValueError(f"Different validation roster for {wave}")
            np.testing.assert_allclose(official["ndcg"], recorded["ndcg"][name], rtol=0, atol=1e-10)
            checks[wave] = official
        if not checks:
            raise ValueError(f"No reported validation metrics for {name}")
        result[name] = checks
    return result


def verify_submission(file, entry, template_keys, flat_keys, row_feeds, expected):
    observed = pl.read_parquet(file)
    signature = blend.sha256(file)
    if (signature != entry["sha256"] or observed.schema != SCHEMA or observed.height != entry["rows"]
            or not observed.select(KEYS).equals(template_keys)
            or not observed["score"].is_finite().fill_null(False).all()):
        raise ValueError(f"Submission does not match the report or template: {file}")
    aligned = flat_keys.join(observed, on=KEYS, how="left", validate="1:1", maintain_order="left")["score"]
    if aligned.null_count():
        raise ValueError(f"Submission candidate keys differ from the flat model inputs: {file}")
    values = aligned.to_numpy()
    reference = np.asarray(expected, dtype=np.float32)
    np.testing.assert_array_equal(values.view(np.uint32), reference.view(np.uint32), err_msg=str(file))
    items = flat_keys["item_id"].to_numpy()
    order = np.lexsort((items, -values, row_feeds))
    np.testing.assert_array_equal(order, np.lexsort((items, -reference, row_feeds)), err_msg=str(file))
    return {
        "file": str(file.resolve()), "rows": len(values), "feeds": template_keys["feed_id"].n_unique(),
        "sha256": signature, "template_order_verified": True, "score_bits_verified": True,
        "flat_score_sha256": array_sha256(values, "<f4"),
        "ranked_candidate_keys_sha256": array_sha256(flat_keys.to_numpy()[order], "<i4"),
    }


def run(args):
    report_file = args.output / "blend-report.json"
    report = json.loads(report_file.read_text())
    alignment = json.loads(blend.ALIGNMENT.read_text())
    if any(report["candidate_keys_sha256"][split] != receipt["candidate_keys_sha256"]
           for split, receipt in alignment.items()):
        raise ValueError("The report uses a different flat candidate order")
    scorer, signature = validation.organizer_scorer(args.official_zip)
    table, row_feeds, keys = blend.load_split(args.flat, "val", alignment["val"])
    labeled = validation_frame(args, table, row_feeds, keys)
    scores = replay(report, "val", alignment, table, row_feeds, keys, args)
    files = report["submissions"]
    names = {report["best_standalone_pilot"], *args.compare}
    names.update(set(files).difference({"standalone_pilot", "exploratory_public_best_blend"}))
    metrics = official_metrics(report, scores, labeled, blend.wave_masks(table), row_feeds, scorer, names)
    del scores, labeled

    table, row_feeds, keys = blend.load_split(args.flat, "test", alignment["test"])
    scores = replay(report, "test", alignment, table, row_feeds, keys, args)
    flat_keys = pl.DataFrame({"feed_id": keys[:, 0], "item_id": keys[:, 1]})
    template = args.template or args.raw / "sample_submission.parquet"
    template_keys = pl.read_parquet(template, columns=KEYS)
    submissions = {
        name: verify_submission(args.output / Path(entry["file"]).name, entry,
                                template_keys, flat_keys, row_feeds, scores[name])
        for name, entry in files.items()
    }
    result = {
        "blend_report_sha256": blend.sha256(report_file), "organizer_scorer_sha256": signature,
        "validation_keys_and_labels_match_raw": True, "validation": metrics,
        "template_sha256": blend.sha256(template), "submissions": submissions,
    }
    target = args.output / "verification.json"
    write_json(target, result)
    print(target.resolve(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Directory holding the completed blend report")
    parser.add_argument("--flat", type=Path, default=blend.FLAT)
    parser.add_argument("--parents", type=Path, default=blend.PARENTS)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--template", type=Path)
    parser.add_argument("--official-zip", type=Path, default=OFFICIAL_ZIP)
    parser.add_argument("--compare", action="append", default=[], help="Additional reported model to score on val")
    run(parser.parse_args())


if __name__ == "__main__":
    main()

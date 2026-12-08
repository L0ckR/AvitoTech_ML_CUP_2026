"""Measure the effect of training-set size on FDX before and after the same temporal adaptation."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
from avito_ranker.metrics import ndcg_per_feed

from neural_prepare import write_json
from .. import validation
from ..fdx_pilot import blend, verify

MODEL = "fdx-trajectory-temporal"


def compare(student, standalone, pilot):
    params = SimpleNamespace(raw=blend.TEMPLATE.parent, flat=blend.FLAT)
    alignment = json.loads(blend.ALIGNMENT.read_text())
    table, row_feeds, keys = blend.load_split(blend.FLAT, "val", alignment["val"])
    labels = verify.validation_frame(params, table, row_feeds, keys)
    masks = {wave: m for wave, m in blend.wave_masks(table).items() if wave in ("early", "late", "held")}
    starts, sizes = (table[n].to_numpy() for n in ("cand_off", "M"))
    users, feeds = (table[n].to_numpy() for n in ("user_id", "feed_id"))
    scorer, signature = validation.organizer_scorer(blend.CACHE / "baseline.zip")
    package = json.loads((standalone / "standalone.json").read_text())
    if package["model"] != MODEL:
        raise ValueError("Unexpected submission model")
    output = {}
    for kind, name in (("train_only", "fdx"), ("adapted", MODEL)):
        per_feed, provenance = {}, {}
        waves = {k: {} for k in masks}
        for source, folder in (("pilot", pilot), ("candidate", student)):
            scores, sha = blend.load_scores(folder, name, "val", len(labels))
            provenance[source] = sha
            if (source, kind) == ("candidate", "adapted") and sha != package["prediction_sha256"]["val"]:
                raise ValueError("Standalone validation predictions changed")
            values = ndcg_per_feed(scores, labels["target"].to_numpy(), starts, sizes)
            per_feed[source] = values
            framed = labels.with_columns(pl.Series("score", scores))
            for wave, mask in masks.items():
                official = scorer(framed.filter(mask[row_feeds]))
                np.testing.assert_allclose(official["ndcg"], values[mask].mean(), atol=1e-10, rtol=0)
                if (source, kind) == ("candidate", "adapted"):
                    np.testing.assert_allclose(official["ndcg"], package["ndcg"][wave], atol=1e-10, rtol=0)
                waves[wave][source] = official["ndcg"]
        for wave, mask in masks.items():
            waves[wave]["feeds"] = int(mask.sum())
            waves[wave]["paired"] = blend.pair(per_feed["candidate"][mask], per_feed["pilot"][mask],
                                               users[mask], feeds[mask])
        output[kind] = dict(waves=waves, val_sha256=provenance)

    _, test_rows, test_keys = blend.load_split(blend.FLAT, "test", alignment["test"])
    score, _ = blend.load_scores(student, MODEL, "test", len(test_rows), package["prediction_sha256"]["test"])
    forecast = verify.verify_submission(standalone / "submission.parquet", package["submission"],
                                        pl.read_parquet(blend.TEMPLATE, columns=validation.KEYS),
                                        pl.DataFrame(test_keys, schema=validation.KEYS, orient="row"), test_rows, score)
    result = dict(organizer_scorer_sha256=signature, comparisons=output, submission=forecast)
    write_json(standalone / "comparison.json", result)
    print({k: v["waves"]["held"] for k, v in output.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--standalone", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, default=blend.CACHE / "fdx-pilot-dec02")
    args = parser.parse_args()
    compare(args.student, args.standalone, args.pilot)

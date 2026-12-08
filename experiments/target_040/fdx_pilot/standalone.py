"""Export one fitted temporal FDX model without historical project predictions."""
import argparse
from pathlib import Path

import numpy as np
from avito_ranker.data.flatten import read_flat, read_feeds
from avito_ranker.ensemble.feeds import FeedIndex
from avito_ranker.metrics import ndcg_per_feed
from avito_ranker.paths import path

from neural_prepare import write_json
from .blend import load_scores, serialize_submission, wave_masks


def package(source, output, model):
    output.mkdir(parents=True, exist_ok=True)
    receipt = {"model": model, "prediction_sha256": {}}
    for split in ("val", "test"):
        table = read_feeds(split)
        index = FeedIndex.from_table(table)
        rows = read_flat(split, "cand_fidx")
        items = read_flat(split, "cand_item_id")
        if not np.array_equal(rows, np.repeat(np.arange(len(table)), index.sizes)):
            raise ValueError(f"{split} feed offsets and candidate rows disagree")
        scores, signature = load_scores(source, model, split, len(items))
        receipt["prediction_sha256"][split] = signature
        if split == "val":
            masks = wave_masks(table)
            values = ndcg_per_feed(scores, read_flat(split, "cand_target"), index.offsets, index.sizes)
            receipt["ndcg"] = {k: float(values[masks[k]].mean()) for k in ("early", "late", "held")}
        else:
            keys = np.column_stack((table["feed_id"].to_numpy()[rows], items))
            receipt["submission"] = serialize_submission(output / "submission.parquet", scores, keys,
                                                         path("data.competition") / "sample_submission.parquet")
    write_json(output / "standalone.json", receipt)
    print(receipt, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="fdx-trajectory-temporal")
    args = parser.parse_args()
    package(args.source, args.output, args.model)

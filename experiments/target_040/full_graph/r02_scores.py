"""Produce per-seed standardized r02 source scores for the held-out or test feeds."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import polars as pl
import torch

from neural_data import FeedData, collate_feeds
from neural_prepare import prepare_features, write_json
from experiments.target_039.large_signal_search.retrieved_history_ranker.distillation.teacher import (
    TRANSFER_FIELDS, load_models,
)
from ..warm_adaptation.run import within_feed


@torch.inference_mode()
def forecast(split, args):
    src = args.raw / split
    files = sorted((src / "impressions").glob("part-*.parquet"))
    if len(files) != 64:
        raise ValueError(f"Incomplete {split} impressions")
    args.work.mkdir(parents=True, exist_ok=True)
    feature_dir = (args.validation_features if split == "val" else args.work / "test-features")
    absent = [p for p in files if not (feature_dir / p.name).is_file()]
    if absent:
        prepare_features(src, absent, feature_dir)
    models, spec, source_hashes = load_models(args.device)
    data = FeedData(src, history_limit=spec["model_params"]["history_limit"], features=feature_dir,
                    feature_names=spec["feature_names"], prior_table=args.priors)
    data.set_normalization(spec["normalization"])
    lengths = np.diff(data.offsets)
    order = np.argsort(lengths, kind="stable")
    values = np.full((len(models), len(data.keys)), np.nan, dtype=np.float32)
    for j in range(0, len(order), args.batch_size):
        ids = order[j:j+args.batch_size]
        sample = collate_feeds([data[int(i)] for i in ids])
        batch = {k: sample[k].to(args.device) for k in TRANSFER_FIELDS}
        ids_flat = np.concatenate([np.arange(data.offsets[i], data.offsets[i+1]) for i in ids])
        mask = ~batch["candidate_padding"]
        for model_index, model in enumerate(models):
            values[model_index, ids_flat] = model(batch)[mask].float().cpu().numpy()
    if not np.isfinite(values).all():
        raise ValueError(f"Missing logits for {split}")
    score = np.zeros(len(data.keys), "f4")
    for member in values:
        score += within_feed(member, data.offsets) / len(values)
    table = data.keys.with_columns(pl.Series("score", score))
    rows, feeds = {"val": (1389971, 14423), "test": (2904806, 28595)}[split]
    if (table.height != rows or table["feed_id"].n_unique() != feeds or
            table.select(pl.struct("feed_id","item_id").n_unique()).item() != rows):
        raise ValueError(f"Incomplete scores on {split}")
    dest = args.work / f"r02-{split}.parquet"
    tmp = dest.with_suffix(".partial")
    table.write_parquet(tmp)
    tmp.replace(dest)
    with dest.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    write_json(dest.with_suffix(".json"), dict(split=split, rows=rows, feeds=feeds,
               score_sha256=digest, source_checkpoint_sha256=source_hashes,
               prior_sha256=hashlib.sha256(args.priors.read_bytes()).hexdigest(),
               device=args.device, batch_size=args.batch_size))
    print(split, rows, digest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("val","test"))
    parser.add_argument("--raw", type=Path, default=Path(".cache/target040/raw/competition"))
    parser.add_argument("--work", type=Path, default=Path(".cache/target040/graph-pool"))
    parser.add_argument("--validation-features", type=Path, default=Path(".cache/target040/warm_adaptation/features"))
    parser.add_argument("--priors", type=Path, default=Path("solution/item_priors.parquet"))
    parser.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=12)
    options = parser.parse_args()
    torch.set_num_threads(options.threads)
    torch.set_float32_matmul_precision("highest")
    forecast(options.split, options)

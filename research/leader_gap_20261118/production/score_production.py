"""Inference only. PYTHONPATH=/tmp/avito-neural-deps:. OMP_NUM_THREADS=2 POLARS_MAX_THREADS=3."""
from pathlib import Path
import argparse
import tempfile
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from neural_data import FeedData
from neural_model import HistoryRanker
from neural_train import predictions

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("/tmp/avito-gap-prodscores.parquet"))
    args = parser.parse_args()
    raw = Path("/tmp/avito-ml-cup-2026/neural-raw/train")
    features = Path("/tmp/avito-ml-cup-2026/prep-r01-output/features/train")
    model_root = Path("solution/history-neural-fulltrain-r02")
    priors = pl.read_parquet("solution/item_priors.parquet")
    torch.set_num_threads(2)
    models = [torch.load(model_root / f"seed-{seed}/model.pt", map_location="cpu", weights_only=True)
              for seed in (666, 42, 2026)]
    out = []
    for part in (2, 21):
        source = next((raw / "impressions").glob(f"part-{part:05d}-*.parquet"))
        take = pl.col("feed_id") % 5 == 0
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sample.parquet"
            pl.scan_parquet(source).filter(take).collect().write_parquet(path)
            numeric = pl.scan_parquet(features / source.name).filter(take).collect()
            d = FeedData(raw, history_limit=models[0]["model_params"]["history_limit"],
                         features=numeric, feature_names=models[0]["feature_names"],
                         prior_table=priors, files=[path])
        scores = []
        for i, ck in enumerate(models):
            model = HistoryRanker(**ck["model_params"])
            model.load_state_dict(ck["state_dict"])
            d.set_normalization(ck["normalization"])
            frame = predictions(model, d, np.arange(len(d)), SimpleNamespace(batch_size=32, device="cpu"))
            scores.append(frame["score"].alias(f"s{i}"))
        pred = d.keys.with_columns(*scores, pl.Series("pos", d.positions.numpy()).cast(pl.Int16))
        ranks = [pl.col(name).rank("average").over("feed_id") for name in ("s0", "s1", "s2")]
        pred = pred.with_columns((pl.mean_horizontal(ranks) / pl.len().over("feed_id")).alias("nn"))
        out.append(numeric.join(pred.select("feed_id", "item_id", "pos", "nn"),
                                on=["feed_id", "item_id", "pos"], validate="1:1"))
        print(f"scored {part=} {len(d)=}", flush=True)
    pl.concat(out).write_parquet(args.output)

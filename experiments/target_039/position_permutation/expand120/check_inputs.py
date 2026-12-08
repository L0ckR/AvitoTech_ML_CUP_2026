"""Replay a regenerated old feature shard through the original r02 input and scoring path."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch

from experiments.target_039.position_permutation.refit import train as r02
from .train import HERE, WORK


def main():
    r02.set_libraries("cpu")
    path, = (WORK / "replay").glob("*.parquet")
    source = Path(json.loads(r02.INVENTORY.read_text())[path.name])
    state = r02.load_state(42)
    inputs = [k for k in state["feature_names"] if not k.startswith("item_")]
    keys = ["feed_id", "item_id", "pos"]
    rebuilt = pl.read_parquet(path, columns=keys + inputs).sort(keys)
    ids = rebuilt["feed_id"].unique().sort()
    cached = (pl.scan_parquet(r02.FEATURES / "train" / path.name)
              .filter(pl.col("feed_id").is_in(ids.implode())).select(keys + inputs).sort(keys).collect())
    if not cached.select(keys).equals(rebuilt.select(keys)):
        raise ValueError("Missing raw-to-feature occurrence keys")
    before, after = cached.select(inputs).to_numpy(), rebuilt.select(inputs).to_numpy()
    np.testing.assert_array_equal(np.isnan(before), np.isnan(after))
    discrepancy = np.abs(np.nan_to_num(before - after, nan=0))
    chosen = ids[np.linspace(0, len(ids) - 1, 64, dtype=int)]
    stats = {"shard": path.name, "compared_feeds": len(ids), "compared_rows": len(rebuilt),
             "numeric_before_priors": len(inputs), "numeric_features_after_priors": len(state["feature_names"]),
             "max_absolute_feature_difference": float(discrepancy.max()),
             "different_values_per_column": dict(zip(inputs, (discrepancy > 0).sum(axis=0).astype(int).tolist())),
             "scored_feeds": len(chosen)}
    prior = pl.read_parquet(r02.PRIOR)
    model = r02.model_from(state, "cpu").eval()
    with TemporaryDirectory() as scratch:
        member = Path(scratch) / path.name
        pl.scan_parquet(source).filter(pl.col("feed_id").is_in(chosen.implode())).collect().write_parquet(member)
        scores = []
        for table in (cached, rebuilt):
            numeric = table.filter(pl.col("feed_id").is_in(chosen.implode()))
            data = r02.FeedData(r02.RAW, features=numeric, feature_names=state["feature_names"],
                                prior_table=prior, history_limit=256, files=[member])
            data.set_normalization(state["normalization"])
            values = []
            with torch.inference_mode():
                for k in range(0, len(data), 8):
                    batch = r02.device_batch([data[i] for i in range(k, min(k+8, len(data)))], "cpu")
                    values.append(model(batch)[~batch["candidate_padding"]].numpy())
            scores.append(np.concatenate(values))
        occurrence = data.positions.numpy()
        feeds = data.keys["feed_id"].to_numpy()
        ranks = [r02.ordinal(feeds, occurrence, x) for x in scores]
        delta = np.abs(scores[0] - scores[1])
        stats.update(scored_rows=len(feeds), changed_ranks=int(np.sum(ranks[0] != ranks[1])),
                     changed_logits=int(np.sum(delta > 0)), max_abs_logit_difference=float(delta.max()))
    if stats["max_abs_logit_difference"] > 1e-4 or stats["changed_ranks"] > 5:
        raise ValueError(f"Regenerated r02 inputs break scoring parity: {stats}")
    (HERE / "input_parity.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()

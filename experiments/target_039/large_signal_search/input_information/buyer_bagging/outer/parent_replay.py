"""An independent eager CPU forward for real archived source states and official feeds."""

import numpy as np
import polars as pl
import torch

from neural_data import FeedData, collate_feeds
from neural_model import HistoryRanker
from experiments.target_039.position_permutation.refit import train as native
from .train import WORK, SEEDS, save
from ....target_guided_updates.evaluate import FIT_END, TUNE_END


def main():
    torch.set_num_threads(2)
    root = native.VAL
    paths = sorted((root / "impressions").glob("*.parquet"))[::19]
    prepared = pl.read_parquet([native.FEATURES / "val" / p.name for p in paths])
    first = torch.load(native.TEACHER / "seed-42/pretrained.pt", weights_only=True, map_location="cpu")
    d = FeedData(
        root,
        history_limit=256,
        features=prepared,
        prior_table=native.PRIOR,
        feature_names=first["feature_names"],
        files=paths,
    )
    d.set_normalization(first["normalization"])
    time = d.feeds["timestamp"].to_numpy()
    rng = np.random.default_rng(883424)
    earlier = rng.choice(np.flatnonzero((time > FIT_END) & (time <= TUNE_END)), 16, replace=False)
    later = rng.choice(np.flatnonzero(time > TUNE_END), 16, replace=False)
    take = np.sort(np.r_[earlier, later])
    rows = np.concatenate([np.arange(d.offsets[k], d.offsets[k + 1]) for k in take])
    ref = d.keys[rows].with_row_index("source_row")
    ordered = (
        pl.scan_parquet(str(root / "impressions/*.parquet"))
        .select("feed_id", "item_id", "timestamp")
        .explode("item_id")
        .sort("feed_id", "item_id")
        .collect()
    )
    held = ordered.filter(pl.col("timestamp") > FIT_END).with_row_index("held_row")
    idxs = ref.join(held, on=["feed_id", "item_id"], how="left", validate="1:1", maintain_order="left")[
        "held_row"
    ]
    assert idxs.null_count() == 0
    idxs = idxs.to_numpy()
    out = {}
    for seed in SEEDS:
        state = torch.load(
            native.TEACHER / f"seed-{seed}/pretrained.pt", weights_only=True, map_location="cpu"
        )
        m = HistoryRanker(**state["model_params"])
        m.load_state_dict(state["state_dict"])
        m.eval()
        predictions = []
        with torch.inference_mode():
            for start in range(0, len(take), 4):
                inputs = collate_feeds([d[int(k)] for k in take[start : start + 4]])
                predictions.append(m(inputs)[~inputs["candidate_padding"]].cpu().numpy())
        direct = np.concatenate(predictions)
        with np.load(WORK / f"seed-{seed}.npz") as p:
            actual = p["production"][p["row_fold"] == -1][idxs]
        delta = direct.astype("f8") - actual
        tops = 0
        first = 0
        for j in take:
            n = int(d.offsets[j + 1] - d.offsets[j])
            tops += int(np.argmax(direct[first : first + n]) != np.argmax(actual[first : first + n]))
            first += n
        maxerr = float(np.max(abs(delta)))
        rms = float(np.sqrt(np.mean(delta**2)))
        assert maxerr < 0.006 and rms < 0.0008
        out[str(seed)] = dict(rows=len(actual), rms=rms, maximum_absolute=maxerr, changed_first_places=tops)
    save("parent-replay", dict(real_feeds=len(take), seeds=out))


if __name__ == "__main__":
    main()

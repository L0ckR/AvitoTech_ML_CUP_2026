"""Test whether the most common event type helps a frozen r02 ranker."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from experiments.target_039.frozen_readout.measure import FEATURES, ranked
from experiments.target_039.retrieval.measure import FIT_END, KEYS, TUNE_END, VAL
from experiments.target_039.retrieval.measure import ordinal, paired_statistics, per_feed_ndcg
from neural_data import FeedData, collate_feeds
from neural_model import HistoryRanker

CHECKPOINT = ROOT / "solution/history-neural-fulltrain-r02/seed-666/model.pt"
MODES = ("clean", "without_type1", "matched_mask", "shuffle_type")


def perturb(batch, identifiers):
    padding = batch["history_padding"]
    event_type = batch["history_type"]
    group = batch["history_category"].numpy() * 8 + np.searchsorted([8, 32, 64, 128], np.arange(padding.shape[1]))
    remove = (~padding) & (event_type == 1)
    control = torch.zeros_like(padding)
    permuted = event_type.clone()
    changed = 0
    for row, feed in enumerate(identifiers):
        rng = np.random.default_rng(int(feed) ^ 2804)
        valid = np.flatnonzero(~padding[row].numpy())
        order = valid[np.argsort(group[row, valid], kind="stable")]
        boundaries = np.flatnonzero(np.diff(group[row, order])) + 1
        for match in np.split(order, boundaries):
            if not len(match):
                continue
            shuffled = rng.permutation(match)
            drop = int(remove[row, match].sum())
            control[row, shuffled[:drop]] = True
            permuted[row, match] = event_type[row, shuffled]
        changed += int(torch.any(remove[row] != control[row]))
    if not torch.equal(remove.sum(1), control.sum(1)):
        raise ValueError("The matched control changed the number of masked events")
    return [batch, {**batch, "history_padding": padding | remove}, {**batch, "history_padding": padding | control},
            {**batch, "history_type": permuted}], (int(remove.sum()), int((~padding).sum()), changed)


@torch.inference_mode()
def infer(dataset, model, selected):
    metadata = dataset.feeds[selected].sort("feed_id")
    order = selected[np.lexsort((np.diff(dataset.offsets)[selected], np.diff(dataset.history_offsets)[selected] // 16))]
    values = {mode: np.full(len(dataset.keys), np.nan, dtype=np.float32) for mode in MODES}
    keys = dataset.feeds["feed_id"].to_numpy()
    support = np.zeros(3, dtype=np.int64)
    for start in range(0, len(order), 24):
        indices = order[start:start+24]
        batch = collate_feeds([dataset[int(i)] for i in indices])
        positions = np.concatenate([np.arange(dataset.offsets[i], dataset.offsets[i+1]) for i in indices])
        valid = ~batch["candidate_padding"]
        variants, n = perturb(batch, keys[indices])
        support += n
        for name, candidate in zip(MODES, variants):
            values[name][positions] = model(candidate)[valid].numpy()
        if start % (24 * 100) == 0:
            print(json.dumps({"scored_feeds": start + len(indices)}), flush=True)
    complete = np.isfinite(values["clean"])
    target = dataset.targets.numpy().astype(np.int8)
    frame = dataset.keys.with_columns(pl.Series("target", target), *(pl.Series(name, score) for name, score in values.items()))
    return frame.filter(complete).sort(KEYS), metadata, support


def metrics(frame, metadata):
    starts, _, seed_ranks, r02 = ranked(frame, False)
    feed, item, target = (frame[name].to_numpy() for name in (*KEYS, "target"))
    np.testing.assert_array_equal(feed[starts], metadata["feed_id"])
    cluster = metadata["user_id"].to_numpy().astype(np.int64)
    cluster = np.where(cluster > 0, cluster, -feed[starts].astype(np.int64)-1)
    split = metadata["timestamp"].to_numpy() <= TUNE_END
    modes = {"r02": r02}
    for name in MODES:
        single = ordinal(feed, item, frame[name].to_numpy())
        modes[name] = single
        modes[f"{name}_blend25"] = ordinal(feed, item, 0.75 * seed_ranks + 0.25 * single)
    ndcg = {name: per_feed_ndcg(feed, target, score)[1] for name, score in modes.items()}
    refs = (("without_type1", "clean"), ("without_type1", "matched_mask"), ("shuffle_type", "clean"))
    result = {}
    for name, mask in (("tuning", split), ("late", ~split)):
        tests = [*refs, *((f"{a}_blend25", f"{b}_blend25") for a, b in refs), ("without_type1_blend25", "r02")]
        result[name] = {"ndcg": {key: float(v[mask].mean()) for key, v in ndcg.items()},
                        "comparisons": {f"{a}_vs_{b}": paired_statistics((ndcg[a] - ndcg[b])[mask], cluster[mask]) for a,b in tests}}
    return result


def run(output):
    torch.set_num_threads(6)
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = HistoryRanker(**checkpoint["model_params"])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    dataset = FeedData(VAL, features=FEATURES, prior_table=ROOT/"solution/item_priors.parquet",
                       feature_names=checkpoint["feature_names"], history_limit=model.history_limit)
    dataset.set_normalization(checkpoint["normalization"])
    selected = np.flatnonzero(dataset.feeds["timestamp"].to_numpy() > FIT_END)
    frame, metadata, sizes = infer(dataset, model.eval(), selected)
    result = {"type1_events": int(sizes[0]), "all_events": int(sizes[1]), "feeds_with_different_matched_mask": int(sizes[2]),
              "metrics": metrics(frame, metadata)}
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    run(cli.parse_args().output)

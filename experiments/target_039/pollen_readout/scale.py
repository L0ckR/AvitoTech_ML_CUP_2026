"""Repeat the Pollen value-pooling comparison on every eligible randomized fit feed."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import polars as pl
import torch

from experiments.neural_fulltrain_20261117.compare import paired_bootstrap
from experiments.target_039.pollen_readout.measure import (
    BATCH, FIT_END, SEED, TUNE_END, FieldHead, batches, checks, listnet, ordinal, per_feed_ndcg, source,
)
from experiments.target_039.terminal_mask.measure import SID

SEEDS = (SEED, 20261119)
EPOCHS = 4
MATCHED_UPDATES = 128
ARMS = (("arithmetic", False), ("pollen", True))


def fit_and_score(data):
    x, category, anchor, labels, old, feed, item, widths, ids, starts, sizes, users, times = data
    hold = times > FIT_END
    known_held_users = users[hold & (users > 0)]
    eligible = np.flatnonzero(~hold & ((users <= 0) | ~np.isin(users, known_held_users)))
    held = np.flatnonzero(hold)
    kept = np.repeat(hold, sizes)
    if (len(eligible), len(held), int(kept.sum())) != (7533, 6880, 662210):
        raise ValueError("Unexpected size of user-disjoint fit or official held slices")
    features, categories, base, target = map(torch.from_numpy, (x, category, anchor, labels.astype(np.float32)))
    official_rank = old[kept]
    final_step = EPOCHS * ((len(eligible) + BATCH - 1) // BATCH)
    checkpoints = (MATCHED_UPDATES, final_step)
    results = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        schedule = [rng.permutation(eligible) for _ in range(EPOCHS)]
        results[seed] = {}
        for name, geometric in ARMS:
            torch.manual_seed(seed)
            model = FieldHead(widths, geometric)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.02)
            step, candidates_seen = 0, 0
            predictions = {}
            epoch_losses = []
            for order in schedule:
                losses = []
                for rows, group, count in batches(order, starts, sizes):
                    scores = base[rows] + model(features[rows], categories[rows])
                    loss = listnet(scores, target[rows], torch.from_numpy(group), count)
                    if not torch.isfinite(loss):
                        raise ValueError(f"Nonfinite loss for {name} seed {seed}, update {step + 1}")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    step += 1
                    candidates_seen += len(rows)
                    losses.append(float(loss.detach()))
                    if step in checkpoints:
                        rank = held_ranks(model, features, categories, base, held, starts, sizes, feed[kept], item[kept])
                        predictions[step] = rank
                        print(json.dumps({"seed": seed, "arm": name, "updates": step,
                                          "candidate_exposures": candidates_seen}), flush=True)
                epoch_losses.append(float(np.mean(losses)))
            if list(predictions) != list(checkpoints):
                raise ValueError("Incomplete training or missing fixed checkpoint")
            results[seed][name] = {"ranks": predictions, "losses": epoch_losses,
                                   "parameters": sum(p.numel() for p in model.parameters())}

    return report(data, kept, hold, official_rank, results, checkpoints, eligible)


@torch.inference_mode()
def held_ranks(model, features, categories, base, held, starts, sizes, feed, item):
    model.eval()
    outputs = [
        (base[rows] + model(features[rows], categories[rows])).numpy()
        for rows, _, _ in batches(held, starts, sizes)
    ]
    model.train()
    return ordinal(feed, item, np.concatenate(outputs))


def report(data, kept, hold, official_rank, results, checkpoints, eligible):
    _, _, _, labels, _, feed, item, _, ids, _, sizes, users, times = data
    sid = pl.read_parquet(SID).sort("feed_id")
    np.testing.assert_array_equal(ids[hold], sid["feed_id"].to_numpy())
    feed, item, labels = feed[kept], item[kept], labels[kept]
    clusters = np.where(users[hold] > 0, users[hold], -ids[hold].astype(np.int64) - 1)
    early = times[hold] <= TUNE_END
    size = sizes[hold]
    bounds = np.repeat(size, size)
    offsets = np.r_[0, np.cumsum(size)[:-1]]
    medium = (size >= 51) & (size <= 119)

    def ndcg(rank):
        return per_feed_ndcg(feed, labels, rank)[1]

    original = ndcg(official_rank)
    np.testing.assert_allclose(original, sid["r02"].to_numpy(), atol=1e-12, rtol=0)
    incumbent = np.where(medium, sid["deployment_behavioral"].to_numpy(), original)
    out = {}
    segments = {}
    for step in checkpoints:
        forecasts = {
            str(seed): {arm: values["ranks"][step] for arm, values in models.items()}
            for seed, models in results.items()
        }
        forecasts["two_seed"] = {
            arm: ordinal(feed, item, forecasts[str(SEEDS[0])][arm] + forecasts[str(SEEDS[1])][arm])
            for arm, _ in ARMS
        }
        out[step] = {}
        for group, ranks in forecasts.items():
            score = {"r02": original, "incumbent": incumbent}
            top1_changes = {}
            for arm, rank in ranks.items():
                score[arm] = ndcg(rank)
                blended = ndcg(ordinal(feed, item, 3 * official_rank + rank))
                score[f"sid_{arm}"] = np.where(medium, incumbent, blended)
                changed = (rank == bounds) & (official_rank != bounds)
                top1_changes[arm] = np.add.reduceat(changed.astype(np.int8), offsets) > 0
            comparisons = (("pollen", "arithmetic"), ("pollen", "r02"), ("sid_pollen", "sid_arithmetic"),
                           ("sid_pollen", "incumbent"), ("sid_arithmetic", "incumbent"))
            out[step][group] = {
                wave: {"feeds": int(mask.sum()), "ndcg": {k: float(v[mask].mean()) for k, v in score.items()},
                       "top1_changed": {k: int(v[mask].sum()) for k, v in top1_changes.items()},
                       "paired": {f"{a}_vs_{b}": paired_bootstrap((score[a] - score[b])[mask], clusters[mask])
                                  for a, b in comparisons}}
                for wave, mask in (("early", early), ("late", ~early))
            }
            if step == checkpoints[-1] and group == "two_seed":
                comparisons = (("pollen", "arithmetic"), ("pollen", "r02"),
                               ("sid_pollen", "incumbent"))
                for name, segment in (("up_to_50", size <= 50), ("51_to_119", medium), ("120_plus", size >= 120)):
                    segments[name] = {}
                    for wave, time_slice in (("early", early), ("late", ~early)):
                        mask = time_slice & segment
                        segments[name][wave] = {
                            "feeds": int(mask.sum()),
                            "paired": {f"{a}_vs_{b}": paired_bootstrap(
                                (score[a] - score[b])[mask], clusters[mask]) for a, b in comparisons},
                        }
    training = {seed: {arm: {k: v for k, v in values.items() if k != "ranks"}
                       for arm, values in models.items()} for seed, models in results.items()}
    return {"eligible_fit_feeds": len(eligible), "eligible_fit_candidates": int(sizes[eligible].sum()),
            "epochs": EPOCHS, "steps_per_arm": checkpoints[-1], "batch_size_feeds": BATCH,
            "seeds": list(SEEDS), "training": training, "checkpoints": out, "segments_at_final_step": segments}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", default=5, type=int)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    checks()
    started = time.monotonic()
    result = fit_and_score(source("linear"))
    result["elapsed_seconds"] = time.monotonic() - started
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

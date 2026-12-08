"""Replay the saved refit weights and rank complete test feeds of length 120 or more."""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from experiments.neural_fulltrain_20261117.compare import digest, ordinal
from experiments.target_039.position_permutation.refit import train
from neural_data import FeedData


HERE = Path(__file__).resolve().parent
TEST = train.RAW.parent / "test"
KEY = ["feed_id", "item_id"]
OUT = Path("/mnt/c/Users/doly2/AppData/Local/Temp/avito-position-refit-20261120/gate120/selected-test-120plus.parquet")
MICROBATCH = 8


def load_selected(seed):
    report = json.loads((train.OUT / f"training-{seed}-selected.json").read_text())
    path = Path(report["weights"])
    if digest(path) != report["weight_sha256"]:
        raise ValueError(f"Refit checkpoint differs for seed {seed}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    source = train.load_state(seed)
    if state["normalization"] != source["normalization"] or state["model_params"] != source["model_params"]:
        raise ValueError("Checkpoint architecture or normalization changed")
    if train.digest(train.TEACHER / f"seed-{seed}/model.pt") != report["baseline_sha256"]:
        raise ValueError("Baseline checkpoint differs")
    return state, report


def score_seed(data, indices, state, device):
    data.set_normalization(state["normalization"])
    model = train.model_from(state, device)
    model.eval()
    sizes = np.diff(data.offsets)
    history = np.diff(data.history_offsets)
    roster = indices[np.lexsort((sizes[indices], history[indices] // 32))]
    row_ids, predictions = [], []
    with torch.inference_mode():
        for off in range(0, len(roster), MICROBATCH):
            rows = roster[off:off+MICROBATCH]
            batch = train.device_batch([data[int(i)] for i in rows], device)
            predictions.append(model(batch)[~batch["candidate_padding"]].float().cpu().numpy())
            row_ids.append(np.concatenate([np.arange(data.offsets[i], data.offsets[i+1]) for i in rows]))
    scores = data.keys[np.concatenate(row_ids)].with_columns(pl.Series("score", np.concatenate(predictions))).sort(KEY)
    if not scores["score"].is_finite().all() or len(scores) != int(sizes[indices].sum()):
        raise ValueError("Nonfinite or incomplete predictions")
    ranks = ordinal(scores["feed_id"].to_numpy(), scores["item_id"].to_numpy(), scores["score"].to_numpy()).astype(np.uint16)
    return scores.select(KEY), ranks


def check_held(states, reports, device):
    val, held = train.prepare_validation(states[train.SEEDS[0]])
    rows = pl.read_parquet(train.OUT / "keys.parquet")
    result = {}
    for seed in train.SEEDS:
        keys, ranks = score_seed(val, held, states[seed], device)
        if not keys.equals(rows):
            raise ValueError("Held prediction keys differ from training run")
        path = train.OUT / f"selected-{seed}.npz"
        if digest(path) != reports[seed]["rank_sha256"]:
            raise ValueError("Frozen validation prediction hash changed")
        with np.load(path) as original:
            np.testing.assert_array_equal(ranks, original["rank"])
        result[str(seed)] = {"identical_ranks": len(rows), "frozen_sha256": digest(path)}
        print(f"Held replay verified, seed {seed}", flush=True)
    return result


def run(device, output):
    train.set_libraries(device)
    if digest(train.PRIOR) != train.PRIOR_SUM:
        raise ValueError("Unexpected full-train item prior")
    states, reports = {}, {}
    for seed in train.SEEDS:
        states[seed], reports[seed] = load_selected(seed)
    held_report = check_held(states, reports, device)
    gc.collect()
    test = FeedData(TEST, history_limit=256, features=train.FEATURES/"test", prior_table=train.PRIOR,
                    feature_names=states[train.SEEDS[0]]["feature_names"])
    if test.targets is not None:
        raise ValueError("Unexpected test labels")
    sizes = np.diff(test.offsets)
    long = np.flatnonzero(sizes >= 120)
    template = (pl.scan_parquet(TEST/"sample_submission.parquet").select(KEY)
                .filter(pl.len().over("feed_id") >= 120).sort(KEY).collect())
    if template["feed_id"].n_unique() != len(long) or len(template) != int(sizes[long].sum()):
        raise ValueError("Raw test and official template disagree about eligibility")
    def ensemble(arm_states):
        stack = []
        for seed in train.SEEDS:
            keys, ranks = score_seed(test, long, arm_states[seed], device)
            if not keys.equals(template) or ranks.shape != (len(template),):
                raise ValueError("Test scores disagree with the official template")
            stack.append(ranks)
        return ordinal(template["feed_id"].to_numpy(), template["item_id"].to_numpy(), np.mean(stack, axis=0, dtype=np.float64))

    # Rebuild the initial r02 on these same test inputs as a test-domain check.
    baseline = ensemble({seed: train.load_state(seed) for seed in train.SEEDS})
    archived = (pl.scan_parquet(train.TEACHER / "submission-ensemble.parquet")
                .filter(pl.len().over("feed_id") >= 120).sort(KEY).collect())
    if not archived.select(KEY).equals(template):
        raise ValueError("Baseline test keys differ")
    base_ranks = archived["score"].to_numpy()
    baseline_changes = int((baseline != base_ranks).sum())
    baseline_top_changes = int(np.count_nonzero((baseline != base_ranks) &
                               (baseline == template.select(pl.len().over("feed_id")).to_series().to_numpy())))
    print(f"Test r02 numerical replay: changed rows={baseline_changes}, first rows={baseline_top_changes}", flush=True)
    rank = ensemble(states)
    scores = template.with_columns(pl.Series("score", rank.astype(np.float32)))
    groups = scores.group_by("feed_id").agg(pl.len().alias("n"), pl.col("score").min().alias("lo"),
                                            pl.col("score").max().alias("hi"), pl.col("score").n_unique().alias("k"))
    if groups.filter((pl.col("lo") != 1) | (pl.col("hi") != pl.col("n")) | (pl.col("k") != pl.col("n"))).height:
        raise ValueError("Duplicate or incorrect ranks")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_suffix(".partial")
    scores.write_parquet(staging, compression="zstd")
    if not pl.read_parquet(staging).equals(scores):
        raise ValueError("Test Parquet round-trip changed scores")
    staging.replace(output)
    result = {
        "path": str(output), "output_sha256": digest(output), "long_feeds": len(long), "rows": len(scores),
        "feeds_exactly_120": int(np.count_nonzero(sizes == 120)), "total_test_feeds": len(sizes),
        "seeds": train.SEEDS, "selected_weights_sha256": {s: reports[s]["weight_sha256"] for s in train.SEEDS},
        "canonical_prior_sha256": train.PRIOR_SUM, "held_rank_replay": held_report,
        "original_r02_test_replay_changed_rows": baseline_changes,
        "original_r02_test_replay_changed_first": baseline_top_changes, "rank_microbatch": MICROBATCH,
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
    }
    manifest = HERE / "prediction.json"
    tmp = manifest.with_suffix(".partial")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(manifest)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    run(args.device, args.output)

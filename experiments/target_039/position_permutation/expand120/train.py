"""Fit both long-feed cohorts from the original r02 checkpoints on the 128-shard sample."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import polars as pl
import torch

from experiments.target_039.position_permutation.mid_refit.train import write_json
from experiments.target_039.position_permutation.refit import train as r02


HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-expand120-20261120")
RANKS = HERE / "ranks"
WEIGHTS = HERE / "weights"


class ObservedShard:
    def __init__(self, data, visits):
        self.data = data
        self.ids = data.feeds["feed_id"].to_numpy()
        self.visits = visits

    def __getitem__(self, index):
        example = self.data[index]
        self.visits.append(self.ids[index])
        return example


def hash_ids(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()


def main(wait_for_pairs=False):
    r02.set_libraries("cuda")
    RANKS.mkdir(exist_ok=True)
    WEIGHTS.mkdir(exist_ok=True)
    pairs_path = HERE / "pairs.parquet"
    manifest = HERE / "matching.json"
    if not wait_for_pairs and not manifest.is_file():
        raise FileNotFoundError(manifest)
    old = pl.read_parquet(r02.HERE / "pairs.parquet").sort("selected_feed_id")
    if r02.digest(r02.HERE / "pairs.parquet") != r02.PAIRS_SUM or r02.digest(r02.PRIOR) != r02.PRIOR_SUM:
        raise ValueError("Frozen original training inputs changed")
    initial = r02.load_state(42)
    val, held = r02.prepare_validation(initial)
    priors = pl.read_parquet(r02.PRIOR)
    print("Loading original 64-shard inputs; updates begin after the 128-shard roster has been frozen", flush=True)
    old_data, old_loc = r02.prepare_training(initial, priors, old)
    while not manifest.is_file():
        time.sleep(5)
    matching = json.loads(manifest.read_text())
    pairs_sha = r02.digest(pairs_path)
    if matching["pairs_sha256"] != pairs_sha:
        raise ValueError("Matched roster or original production prior changed")
    raw = json.loads((WORK / "raw-inventory.json").read_text())
    features = json.loads((WORK / "feature-inventory.json").read_text())
    if set(raw) != set(features) or len(raw) != 128:
        raise ValueError("Expanded training needs paired inputs for all 128 registered shards")
    pairs = pl.read_parquet(pairs_path).sort("selected_feed_id")
    n = len(pairs)
    old_mask = pairs["selected_feed_id"].is_in(old["selected_feed_id"].implode()).to_numpy()
    if n != matching["n_pairs"] or n <= len(old) or not pairs.filter(old_mask).select(old.columns).equals(old):
        raise ValueError("The expanded training must preserve every original matched pair")
    if min(pairs["selected_size"].min(), pairs["control_size"].min()) < 120:
        raise ValueError("Medium or short feed in a long-feed cohort")
    additions = pairs.filter(~old_mask)
    extra_data, extra_loc = r02.prepare_training(initial, priors, additions, expected_feeds=len(additions),
                                                  raw_inventory=raw, feature_inventory=features)
    shards = old_data + extra_data
    loc = {}
    for arm in r02.ARMS:
        indices = np.empty((n, 2), dtype=np.int64)
        indices[old_mask] = old_loc[arm]
        indices[~old_mask] = extra_loc[arm] + [len(old_data), 0]
        loc[arm] = indices
    del priors
    gc.collect()
    summary = {
        "device": torch.cuda.get_device_name(), "pytorch": str(torch.__version__), "held_candidates": 662210,
        "pairs_sha256": pairs_sha, "raw_shards": len(raw), "old_selected": len(old),
        "expanded_pairs": n, "models": {},
    }
    steps = (n + r02.BATCH - 1) // r02.BATCH
    for seed in r02.SEEDS:
        state = r02.load_state(seed)
        for data in [val, *shards]:
            data.set_normalization(state["normalization"])
        source_hash = r02.digest(r02.TEACHER / f"seed-{seed}/model.pt")
        old_record = json.loads((r02.OUT / f"training-{seed}-selected.json").read_text())
        if source_hash != old_record["baseline_sha256"]:
            raise ValueError("Start differs from original r02 checkpoint")
        plan = r02.batch_plan(pairs, seed)
        order = np.concatenate(plan)
        np.testing.assert_array_equal(np.sort(order), np.arange(n))
        for arm, prefix in (("selected", "selected"), ("matched", "control")):
            receipt = RANKS / f"training-{seed}-{arm}.json"
            weights = WEIGHTS / f"{arm}-{seed}.pt"
            ranks = RANKS / f"{arm}-{seed}.npz"
            expected_ids = pairs[f"{prefix}_feed_id"].to_numpy()[order]
            if not receipt.exists():
                visits = []
                observed = [ObservedShard(data, visits) for data in shards]
                model = r02.model_from(state, "cuda")
                print(f"Fitting {arm} seed={seed} feeds={n}", flush=True)
                stats = r02.fit(model, observed, loc[arm], plan, "cuda", seed, 8, expected_feeds=n)
                np.testing.assert_array_equal(visits, expected_ids)
                tensors = {key: value.detach().cpu() for key, value in model.state_dict().items()}
                if not all(torch.isfinite(value).all() and not torch.equal(value, state["state_dict"][key])
                           for key, value in tensors.items()):
                    raise ValueError("Nonfinite or unchanged model tensor")
                stage = weights.with_suffix(".partial")
                torch.save({**state, "state_dict": tensors}, stage)
                stage.replace(weights)
                rank_hash = r02.save_scores(model, val, held, "cuda", seed, arm, 8, output=RANKS)
                stats.update(seed=seed, arm=arm, observed_visits_sha256=hash_ids(visits), rank_sha256=rank_hash,
                             weights=str(weights.relative_to(HERE)), weight_sha256=r02.digest(weights),
                             paired_feed_sha256=pairs_sha, baseline_sha256=source_hash, updated_tensors=len(tensors),
                             history_limit=256, microbatch=8, batch=r02.BATCH, lr=r02.LR, decay=0.01)
                write_json(receipt, stats)
                del model, observed
            record = json.loads(receipt.read_text())
            expected = dict(steps=steps, feeds=n, seed=seed, arm=arm, plan_sha256=hash_ids(order),
                            observed_visits_sha256=hash_ids(expected_ids), paired_feed_sha256=pairs_sha,
                            baseline_sha256=source_hash, rank_sha256=r02.digest(ranks), weight_sha256=r02.digest(weights))
            if any(record[key] != value for key, value in expected.items()):
                raise ValueError("Incomplete or stale training run")
            summary["models"][f"{arm}-{seed}"] = record
    summary["keys_sha256"] = r02.digest(RANKS / "keys.parquet")
    write_json(HERE / "training_audit.json", summary)
    print("Verified expanded selected and matched runs for all three seeds", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-for-pairs", action="store_true", help="Preload original frozen pairs before the expanded roster is ready")
    main(parser.parse_args().wait_for_pairs)

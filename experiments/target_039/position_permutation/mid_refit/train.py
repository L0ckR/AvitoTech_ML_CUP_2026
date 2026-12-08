"""One paired pass over the mid-length cohorts, starting from the final r02 weights."""
import gc
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from experiments.target_039.position_permutation.refit import train as r02


HERE = Path(__file__).resolve().parent
RANKS = HERE / "ranks"
WEIGHTS = HERE / "weights"
N = 24882
PAIRS_SHA = "a983c814dce4494008d215a5e46b33de3e715a2d3a25f860a6e1278f3b6b1932"


def write_json(path, values):
    stage = path.with_suffix(".partial")
    stage.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")
    stage.replace(path)


def main():
    r02.set_libraries("cuda")
    RANKS.mkdir(exist_ok=True)
    WEIGHTS.mkdir(exist_ok=True)
    pairs = pl.read_parquet(HERE / "pairs.parquet").sort("selected_feed_id")
    assert r02.digest(HERE / "pairs.parquet") == PAIRS_SHA
    assert r02.digest(r02.PRIOR) == r02.PRIOR_SUM
    assert json.loads((HERE / "cohort.json").read_text())["pairs_sha256"] == PAIRS_SHA
    for prefix in ("selected", "control"):
        assert pairs[f"{prefix}_size"].is_between(51, 119).all()
    initial = r02.load_state(42)
    val, held = r02.prepare_validation(initial)
    shards, loc = r02.prepare_training(initial, pl.read_parquet(r02.PRIOR), pairs, expected_feeds=N)
    gc.collect()
    summary = {"device": torch.cuda.get_device_name(), "pytorch": str(torch.__version__),
               "held_candidates": 662210, "pairs_sha256": PAIRS_SHA, "models": {}}
    for seed in r02.SEEDS:
        state = r02.load_state(seed)
        for data in [val, *shards]:
            data.set_normalization(state["normalization"])
        plan = r02.batch_plan(pairs, seed)
        visits = np.concatenate(plan)
        np.testing.assert_array_equal(np.sort(visits), np.arange(N))
        plan_hash = r02.hashlib.sha256(visits.astype("<i4").tobytes()).hexdigest()
        assert len(plan) == 389
        original = r02.digest(r02.TEACHER / f"seed-{seed}/model.pt")
        ref = json.loads((r02.OUT / f"training-{seed}-selected.json").read_text())
        assert original == ref["baseline_sha256"]
        for arm in r02.ARMS:
            rankpath = RANKS / f"{arm}-{seed}.npz"
            receipt = RANKS / f"training-{seed}-{arm}.json"
            weights = WEIGHTS / f"{arm}-{seed}.pt"
            if not receipt.exists():
                model = r02.model_from(state, "cuda")
                print(f"training {seed} {arm}", flush=True)
                record = r02.fit(model, shards, loc[arm], plan, "cuda", seed, 8, expected_feeds=N)
                tensors = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                if not all(torch.isfinite(v).all() and not torch.equal(v, state["state_dict"][k])
                           for k, v in tensors.items()):
                    raise ValueError("Nonfinite or unchanged model weights")
                stage = weights.with_suffix(".partial")
                torch.save({**state, "state_dict": tensors}, stage)
                stage.replace(weights)
                ranks_hash = r02.save_scores(model, val, held, "cuda", seed, arm, 8, output=RANKS)
                record.update(seed=seed, arm=arm, baseline_sha256=original, rank_sha256=ranks_hash,
                              weight_sha256=r02.digest(weights), weights=str(weights.relative_to(HERE)),
                              paired_feed_sha256=PAIRS_SHA, history_limit=256, updated_tensors=len(tensors),
                              batch=64, microbatch=8, lr=r02.LR, decay=0.01)
                write_json(receipt, record)
                del model
            record = json.loads(receipt.read_text())
            expected = dict(seed=seed, arm=arm, steps=389, feeds=N, plan_sha256=plan_hash,
                            rank_sha256=r02.digest(rankpath), weight_sha256=r02.digest(weights),
                            paired_feed_sha256=PAIRS_SHA, baseline_sha256=original)
            if any(record[k] != v for k, v in expected.items()):
                raise ValueError("Saved output differs from the registered paired trial")
            with np.load(rankpath, allow_pickle=False) as scores:
                assert scores["rank"].shape == (662210,) and scores["rank"].dtype == np.uint16
            summary["models"][f"{arm}-{seed}"] = record
    summary["keys_sha256"] = r02.digest(RANKS / "keys.parquet")
    write_json(HERE / "training_audit.json", summary)
    print("Completed six arms, verified source, ranks, pair schedule and weights", flush=True)


if __name__ == "__main__":
    main()

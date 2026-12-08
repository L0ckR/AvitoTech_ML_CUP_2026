"""Independently reload six models and replay a fixed sample of candidate ranks."""

import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from experiments.target_039.position_permutation.refit import train as original
from neural_train import TUNE_END


HERE = Path(__file__).resolve().parent
KEYS = ["feed_id", "item_id"]


def sample_batches(val, held):
    size = np.diff(val.offsets)
    history_size = np.diff(val.history_offsets)
    score_order = held[np.lexsort((size[held], history_size[held] // 32))]
    times = val.feeds["timestamp"].to_numpy()[score_order]
    middle = (size[score_order] >= 51) & (size[score_order] <= 119)
    rng = np.random.default_rng(426662026)
    draws = [rng.choice(np.flatnonzero(middle & period), size=16, replace=False)
             for period in (times <= TUNE_END, times > TUNE_END)]
    chosen = np.unique(np.concatenate(draws) // 8)
    return [score_order[8 * batch:8 * (batch + 1)] for batch in chosen]


def replay(model, data, batches):
    examples, rows = [], []
    model.eval()
    with torch.inference_mode():
        for batch_ids in batches:
            batch = original.device_batch([data[int(i)] for i in batch_ids], "cuda")
            scores = model(batch)[~batch["candidate_padding"]].float().cpu().numpy()
            rows.append(np.concatenate([np.arange(data.offsets[i], data.offsets[i + 1]) for i in batch_ids]))
            examples.append(scores)
    frame = data.keys[np.concatenate(rows)].with_columns(pl.Series("score", np.concatenate(examples))).sort(KEYS)
    # A descending score with ascending item_id ties gives integer ranks from N down to 1.
    frame = frame.sort(["feed_id", "score", "item_id"], descending=[False, True, False]).with_columns(
        (pl.len().over("feed_id") + 1 - pl.col("item_id").cum_count().over("feed_id")).alias("replay"))
    return frame.select(*KEYS, "replay")


def main():
    original.set_libraries("cuda")
    pairs = pl.read_parquet(HERE / "pairs.parquet").sort("selected_feed_id")
    paired_hash = original.digest(HERE / "pairs.parquet")
    assert paired_hash == json.loads((HERE / "cohort.json").read_text())["pairs_sha256"]
    summary = json.loads((HERE / "training_audit.json").read_text())
    assert paired_hash == summary["pairs_sha256"]
    assert len(pairs) == 24882 and summary["pytorch"] == str(torch.__version__)
    keys = pl.read_parquet(HERE / "ranks/keys.parquet")
    official = pl.read_parquet(original.TEACHER / "ensemble-validation.parquet", columns=KEYS).sort(KEYS)
    assert keys.equals(official.cast(keys.schema)) and len(keys) == 662210
    assert original.digest(HERE / "ranks/keys.parquet") == summary["keys_sha256"]
    feed = keys["feed_id"].to_numpy()
    _, sizes = np.unique(feed, return_counts=True)
    expected = np.arange(len(keys)) + 1 - np.repeat(np.cumsum(sizes) - sizes, sizes)
    val, held = original.prepare_validation(original.load_state(42))
    batches = sample_batches(val, held)
    records = {}
    for seed in original.SEEDS:
        src = original.TEACHER / f"seed-{seed}/model.pt"
        state = torch.load(src, map_location="cpu", weights_only=True)
        val.set_normalization(state["normalization"])
        plan = np.concatenate(original.batch_plan(pairs, seed))
        np.testing.assert_array_equal(np.sort(plan), np.arange(len(pairs)))
        unique_plan_hash = original.hashlib.sha256(plan.astype("<i4").tobytes()).hexdigest()
        for arm in original.ARMS:
            name = f"{arm}-{seed}"
            rec = summary["models"][name]
            pt, npz = (HERE / "weights" / f"{name}.pt", HERE / "ranks" / f"{name}.npz")
            assert rec == json.loads((HERE / "ranks" / f"training-{seed}-{arm}.json").read_text())
            assert rec["weight_sha256"] == original.digest(pt) and rec["baseline_sha256"] == original.digest(src)
            assert rec["plan_sha256"] == unique_plan_hash and rec["paired_feed_sha256"] == paired_hash
            assert (rec["steps"], rec["feeds"], rec["rank_sha256"]) == (389, len(plan), original.digest(npz))
            loaded = torch.load(pt, map_location="cpu", weights_only=True)
            assert loaded["normalization"] == state["normalization"] and loaded["model_params"] == state["model_params"]
            old, new = state["state_dict"], loaded["state_dict"]
            assert old.keys() == new.keys() and all(torch.isfinite(v).all() for v in new.values())
            changed = sum(not torch.equal(old[k], new[k]) for k in old)
            assert changed == len(old) == rec["updated_tensors"]
            with np.load(npz, allow_pickle=False) as result:
                ranks = result["rank"]
            assert ranks.shape == expected.shape and ranks.dtype == np.uint16
            np.testing.assert_array_equal(ranks[np.lexsort((ranks, feed))], expected)
            model = original.model_from(loaded, "cuda")
            recalculated = replay(model, val, batches)
            scores = recalculated.join(keys.with_row_index("index"), on=KEYS, validate="1:1")
            assert len(scores) == len(recalculated)
            np.testing.assert_array_equal(scores["replay"].to_numpy(), ranks[scores["index"].to_numpy()])
            records[name] = {"changed_tensors": changed, "total_tensors": len(old), "plan_sha256": unique_plan_hash,
                             "replayed_candidates": len(scores), "replayed_feeds": scores["feed_id"].n_unique()}
            del model
    out = {"rows_per_rank_archive": len(keys), "seeds": original.SEEDS, "models": records,
           "sample": "16 deterministic draws of 51–119 feeds in each wave; replay all members of each original padded batch.",
           "device": torch.cuda.get_device_name(), "pytorch": str(torch.__version__)}
    (HERE / "saved_model_audit.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

"""Verify saved final states, paired feed visits, and keyed seed rankings."""
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from .train import ARMS, HERE, OUT, PAIRS_SUM, SEEDS, TEACHER, batch_plan, digest


def main():
    pairs = pl.read_parquet(HERE / "pairs.parquet").sort("selected_feed_id")
    assert digest(HERE / "pairs.parquet") == PAIRS_SUM
    r02 = TEACHER / "ensemble-validation.parquet"
    roster = pl.read_parquet(OUT / "keys.parquet")
    assert roster.equals(pl.read_parquet(r02, columns=roster.columns).sort(roster.columns).cast(roster.schema))
    report = {}
    for seed in SEEDS:
        source_path = TEACHER / f"seed-{seed}/model.pt"
        source = torch.load(source_path, map_location="cpu", weights_only=True)
        plan = np.concatenate(batch_plan(pairs, seed))
        np.testing.assert_array_equal(np.sort(plan), np.arange(19223))
        plan_digest = hashlib.sha256(plan.astype("<i4").tobytes()).hexdigest()
        for arm in ARMS:
            stats = json.loads((OUT / f"training-{seed}-{arm}.json").read_text())
            path = Path(stats["weights"])
            assert stats["plan_sha256"] == plan_digest and stats["steps"] == 301 and stats["feeds"] == len(plan)
            assert stats["weight_sha256"] == digest(path) and stats["baseline_sha256"] == digest(source_path)
            rank_path = OUT / f"{arm}-{seed}.npz"
            assert stats["rank_sha256"] == digest(rank_path)
            with np.load(rank_path, allow_pickle=False) as predictions:
                assert predictions["rank"].dtype == np.uint16 and len(predictions["rank"]) == len(roster)
            model = torch.load(path, map_location="cpu", weights_only=True)
            assert source["normalization"] == model["normalization"] and source["model_params"] == model["model_params"]
            a, b = source["state_dict"], model["state_dict"]
            assert set(a) == set(b) and all(torch.isfinite(v).all() for v in b.values())
            changed = [k for k,v in b.items() if not torch.equal(v, a[k])]
            assert len(changed) == len(a)
            report[f"{arm}-{seed}"] = {"updated_tensors": len(changed), "total_tensors": len(a),
                                       "pair_plan": plan_digest, "rank_sha256": stats["rank_sha256"],
                                       "weight_sha256": stats["weight_sha256"], "feeds": len(plan), "steps": 301}
    summary = {"device": "NVIDIA GeForce RTX 4070 Ti SUPER (local)", "models": report, "held_candidates": len(roster),
               "keys_sha256": digest(OUT / "keys.parquet"), "pairs_sha256": PAIRS_SUM}
    (HERE / "training_audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""Reload the exported checkpoints and reproduce ranks on complete long validation feeds."""
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from experiments.target_039.position_permutation.mid_refit.audit_saved import KEYS, replay
from experiments.target_039.position_permutation.refit import train as original
from neural_train import TUNE_END


HERE = Path(__file__).resolve().parent


def main():
    original.set_libraries("cuda")
    audit = json.loads((HERE / "training_audit.json").read_text())
    keys = pl.read_parquet(HERE / "ranks/keys.parquet")
    val, held = original.prepare_validation(original.load_state(42))
    size = np.diff(val.offsets)
    history = np.diff(val.history_offsets)
    ordered = held[np.lexsort((size[held], history[held] // 32))]
    time = val.feeds["timestamp"].to_numpy()
    batches = [ordered[i:i + 8] for i in range(0, len(ordered), 8)]
    rng = np.random.default_rng(120128)
    chosen = []
    for early in (True, False):
        pool = [i for i, batch in enumerate(batches)
                if len(batch) == 8 and (size[batch] >= 120).all() and ((time[batch] <= TUNE_END) == early).any()]
        chosen.extend(rng.choice(pool, size=8, replace=False))
    sample = [batches[i] for i in sorted(set(chosen))]
    ids = np.concatenate(sample)
    records = {}
    for seed in original.SEEDS:
        for arm in original.ARMS:
            name = f"{arm}-{seed}"
            record = audit["models"][name]
            weights = HERE / record["weights"]
            archive = HERE / "ranks" / f"{name}.npz"
            assert record["weight_sha256"] == original.digest(weights)
            assert record["rank_sha256"] == original.digest(archive)
            state = torch.load(weights, weights_only=True, map_location="cpu")
            val.set_normalization(state["normalization"])
            scored = replay(original.model_from(state, "cuda"), val, sample)
            with np.load(archive, allow_pickle=False) as packed:
                ranks = keys.with_columns(pl.Series("saved", packed["rank"]))
            checked = scored.join(ranks, on=KEYS, how="left", validate="1:1")
            if (len(checked) != size[ids].sum() or checked["saved"].null_count()
                    or (checked["saved"] != checked["replay"]).any()):
                raise ValueError(f"Saved ranks do not match independent checkpoint scoring for {name}")
            records[name] = len(checked)
    out = {"sample_seed": 120128, "early_feeds": int((time[ids] <= TUNE_END).sum()),
           "late_feeds": int((time[ids] > TUNE_END).sum()), "verified_candidate_ranks": records}
    (HERE / "weight_replay.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()

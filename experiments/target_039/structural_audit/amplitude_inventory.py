"""Reproduce the int8 candidate and history normalization inventory."""

import json
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path("/tmp/avito-model-plan/real_val")
IDX = "item_id__embedding_idx"
HIDX = f"history__{IDX}"

source = (
    pl.scan_parquet(sorted((ROOT / "impressions").glob("*.parquet")))
    .select(IDX, pl.col(HIDX).list.head(128))
    .collect()
)
meta = json.loads((ROOT / "data.meta").read_text())
vectors = np.memmap(ROOT / "data.memmap", mode="r", dtype=meta["dtype"], shape=tuple(meta["shape"]))
rng = np.random.default_rng(99)
result = {}
for name in (IDX, HIDX):
    index = source[name].explode().drop_nulls().to_numpy()
    known = index >= 0
    available = index[known]
    sample = rng.choice(len(available), 100000, replace=False)
    x = vectors[available[sample]].astype(np.float32)
    summary = {
        "amplitude": np.linalg.norm(x, axis=1),
        "max_coordinate": np.abs(x).max(1),
        "zero_fraction": (x == 0).mean(1),
        "saturation": (np.abs(x) >= 125).mean(1),
    }
    result[name] = {
        "missing": float((~known).mean()),
        **{f"{k}_percentiles": np.percentile(v, [1, 10, 50, 90, 99]).tolist() for k, v in summary.items()},
        "at_least_one_abs127": float((summary["max_coordinate"] >= 127).mean()),
    }
print(json.dumps(result, indent=2))

"""Freeze the early-wave weight for blending the two long-feed rank ensembles."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import digest, ordinal, per_feed_ndcg
from experiments.target_039.position_permutation.expand120 import evaluate as expanded
from experiments.target_039.position_permutation.mid_refit.blend.tune import DENOMINATOR, blend_rank


HERE = Path(__file__).resolve().parent
KEYS = expanded.KEYS
MANIFEST = expanded.HERE / "results.json"


def load_wave(early, arms):
    hashes = json.loads(MANIFEST.read_text())["hashes"]
    legacy = expanded.old.HERE
    old_hashes = json.loads((legacy / "gate120/results.json").read_text())["hashes"]
    meta_path = expanded.HERE / "per_feed.parquet"
    if digest(meta_path) != hashes["per_feed"]:
        raise ValueError("Per-feed reference differs from the verified full replacement experiment")
    wave_meta = pl.scan_parquet(meta_path).filter(pl.col("tuning") == early).sort("feed_id").collect()
    meta = wave_meta.filter(pl.col("size") >= 120)
    eligible = pl.col("feed_id").is_in(meta["feed_id"].implode())
    keys_path = expanded.HERE / "ranks/keys.parquet"
    old_keys_path = legacy / "outputs/keys.parquet"
    if digest(keys_path) != hashes["keys"] or digest(old_keys_path) != old_hashes["output_keys"]:
        raise ValueError("Stored rank row keys changed")
    keys = pl.read_parquet(keys_path).cast({k: pl.Int64 for k in KEYS})
    if not keys.equals(pl.read_parquet(old_keys_path).cast(keys.schema)):
        raise ValueError("Legacy and expanded candidate keys differ")
    positions = keys.with_row_index("row").filter(eligible)
    val_path = expanded.old.R02 / "ensemble-validation.parquet"
    if digest(val_path) != hashes["r02"]:
        raise ValueError("Unexpected validation label archive")
    rows = (pl.scan_parquet(val_path).filter(pl.col("tuning") == early)
            .select(pl.col(KEYS).cast(pl.Int64), "target").filter(eligible).sort(KEYS).collect())
    if not positions.select(KEYS).equals(rows.select(KEYS)):
        raise ValueError("Validation targets do not align with complete candidate lists")
    feed, item = (rows[k].to_numpy() for k in KEYS)
    ranks = {}
    for arm in ("incumbent", *arms):
        total = np.zeros(len(rows), dtype=np.int32)
        for seed in expanded.old.SEEDS:
            if arm == "incumbent":
                path, expected = legacy / f"outputs/selected-{seed}.npz", old_hashes[f"selected_{seed}"]
            else:
                path, expected = expanded.HERE / f"ranks/{arm}-{seed}.npz", hashes[f"{arm}-{seed}"]
            if digest(path) != expected:
                raise ValueError(f"Unrecognized seed prediction file {path}")
            with np.load(path, allow_pickle=False) as pack:
                rank = pack["rank"]
                if rank.shape != (len(keys),) or rank.dtype != np.uint16:
                    raise ValueError(f"Invalid stored rank array in {path}")
                total += rank[positions["row"].to_numpy()]
        ranks[arm] = ordinal(feed, item, total)
        ids, check = per_feed_ndcg(feed, rows["target"].to_numpy(), ranks[arm])
        np.testing.assert_array_equal(ids, meta["feed_id"].to_numpy())
        np.testing.assert_allclose(check, meta[arm].to_numpy(), atol=1e-12, rtol=0)
    return rows, meta, ranks, wave_meta


def main():
    rows, meta, ranks, _ = load_wave(True, ("selected",))
    if (len(meta), len(rows)) != (639, 134212):
        raise ValueError("Early tuning requires the complete 120+ segment")
    curve = []
    for numerator in range(DENOMINATOR + 1):
        score = blend_rank(rows, ranks["incumbent"], ranks["selected"], numerator)
        _, ndcg = per_feed_ndcg(rows["feed_id"].to_numpy(), rows["target"].to_numpy(), score)
        curve.append({"numerator": numerator, "ndcg": float(ndcg.mean())})
    best = max(curve, key=lambda entry: entry["ndcg"])
    receipt = {
        "rule": "Maximum early full NDCG among 21 expanded weights equally spaced from 0 to 1, minimum weight on ties.",
        "source_sha256": digest(__file__), "input_manifest_sha256": digest(MANIFEST),
        "feeds": len(meta), "candidates": len(rows), "numerator": best["numerator"], "denominator": DENOMINATOR,
        "early_ndcg": best["ndcg"], "early_selected_curve": curve,
    }
    path = HERE / "selection.json"
    if path.exists():
        if json.loads(path.read_text()) != receipt:
            raise ValueError("Frozen weight or early curve differs from the new run")
    else:
        with path.open("x") as out:
            out.write(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(f"{best['numerator']}/{DENOMINATOR}, early NDCG {best['ndcg']:.12f}, receipt {digest(path)}")


if __name__ == "__main__":
    main()

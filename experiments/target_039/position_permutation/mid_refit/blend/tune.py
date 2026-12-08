"""Select a rank-blend weight on the early wave and freeze it for both comparisons."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import digest, ordinal, per_feed_ndcg
from experiments.target_039.position_permutation.mid_refit import evaluate as mid
from experiments.target_039.position_permutation.refit import evaluate as previous
from experiments.target_039.position_permutation.refit.gate120.evaluate import SID_RUNS


HERE = Path(__file__).resolve().parent
DENOMINATOR = 20
KEYS = previous.KEYS


def load_wave(early, arms):
    hashes = json.loads((mid.HERE / "results.json").read_text())["hashes"]
    keys_path = mid.HERE / "ranks/keys.parquet"
    meta_path = mid.HERE / "per_feed.parquet"
    if digest(keys_path) != hashes["candidate_keys"] or digest(meta_path) != hashes["per_feed"]:
        raise ValueError("Candidate keys or per-feed references have changed")
    wave_meta = pl.scan_parquet(meta_path).filter(pl.col("tuning") == early).sort("feed_id").collect()
    meta = wave_meta.filter(pl.col("size").is_between(51, 119))
    eligible = pl.col("feed_id").is_in(meta["feed_id"].implode())
    all_keys = pl.read_parquet(keys_path).cast({k: pl.Int64 for k in KEYS})
    positions = all_keys.with_row_index("row").filter(eligible)
    file = previous.R02 / "ensemble-validation.parquet"
    if digest(file) != hashes["r02"]:
        raise ValueError("Validation labels have changed")

    def read_wave(path):
        return (pl.scan_parquet(path).filter(pl.col("tuning") == early)
                .with_columns(pl.col(KEYS).cast(pl.Int64)).filter(eligible).sort(KEYS).collect())

    rows = read_wave(file).select(*KEYS, "target")
    if not rows.select(KEYS).equals(positions.select(KEYS)):
        raise ValueError("Validation candidates differ from the archived prediction keys")
    feed, item = (rows[c].to_numpy() for c in KEYS)
    keys_and_labels = rows.select(*KEYS, "target")
    sid_sum = np.zeros(len(rows), dtype=np.int32)
    for directory, seeds, prefix, weight in (
        (previous.SEED_ARCHIVE, previous.SEEDS, "archived_seed", 2),
        (SID_RUNS, (42, 666), "behavioral_sid", 1),
    ):
        for seed in seeds:
            path = directory / f"seed-{seed}/validation_predictions.parquet"
            if digest(path) != hashes[f"{prefix}_{seed}"]:
                raise ValueError(f"Changed SID input {path}")
            frame = read_wave(path)
            if not keys_and_labels.equals(frame.select(*KEYS, "target")):
                raise ValueError(f"SID candidates or labels differ for {path}")
            sid_sum += weight * ordinal(feed, item, frame["score"].to_numpy()).astype(np.int32)
    ranks = {"sid": ordinal(feed, item, sid_sum)}
    for arm in arms:
        total = np.zeros(len(rows), dtype=np.int32)
        for seed in previous.SEEDS:
            path = mid.HERE / f"ranks/{arm}-{seed}.npz"
            if digest(path) != hashes[f"{arm}_{seed}"]:
                raise ValueError(f"Changed refit ranks {path}")
            with np.load(path, allow_pickle=False) as archive:
                total += archive["rank"][positions["row"].to_numpy()]
        ranks[arm] = ordinal(feed, item, total)
    for arm, rank in ranks.items():
        ids, values = per_feed_ndcg(feed, rows["target"].to_numpy(), rank)
        np.testing.assert_array_equal(ids, meta["feed_id"].to_numpy())
        expected = meta["incumbent" if arm == "sid" else arm].to_numpy()
        np.testing.assert_allclose(values, expected, rtol=0, atol=1e-12)
    return rows, meta, ranks, wave_meta


def blend_rank(rows, sid, candidate, numerator):
    if not 0 <= numerator <= DENOMINATOR:
        raise ValueError("Weight outside the declared grid")
    score = (DENOMINATOR - numerator) * sid.astype(np.int32) + numerator * candidate.astype(np.int32)
    return ordinal(rows["feed_id"].to_numpy(), rows["item_id"].to_numpy(), score)


def main():
    rows, meta, ranks, _ = load_wave(True, ("selected",))
    curve = []
    for numerator in range(DENOMINATOR + 1):
        rank = blend_rank(rows, ranks["sid"], ranks["selected"], numerator)
        _, ndcg = per_feed_ndcg(rows["feed_id"].to_numpy(), rows["target"].to_numpy(), rank)
        curve.append({"numerator": numerator, "ndcg": float(ndcg.mean())})
    best = max(curve, key=lambda entry: entry["ndcg"])
    result = {
        "rule": "Maximum mean full NDCG on early feeds 51..119. Ascending grid, first maximum wins.",
        "source_sha256": digest(__file__), "input_manifest_sha256": digest(mid.HERE / "results.json"),
        "feeds": len(meta), "candidates": len(rows),
        "numerator": best["numerator"], "denominator": DENOMINATOR,
        "early_ndcg": best["ndcg"], "early_selected_curve": curve,
    }
    path = HERE / "selection.json"
    if path.exists():
        if json.loads(path.read_text()) != result:
            raise ValueError("Existing frozen selection differs")
    else:
        with path.open("x") as output:
            output.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"{best['numerator']}/{DENOMINATOR}, early NDCG {best['ndcg']:.12f}, freeze SHA256 {digest(path)}")


if __name__ == "__main__":
    main()

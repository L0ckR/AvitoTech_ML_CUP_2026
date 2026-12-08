"""Joint, user-clustered comparison of the two selected ranking hypotheses."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl


def holm(values):
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(values[order] * (len(values) - np.arange(len(values)))))
    return adjusted


def paired_statistics(delta, users, seed=666):
    """Resample users while retaining the competition's equal weight per feed."""
    delta = np.asarray(delta, dtype=np.float64)
    unique, inverse = np.unique(users, return_inverse=True)
    counts = np.bincount(inverse)
    sums = np.bincount(inverse, weights=delta)
    effect = float(delta.mean())
    rng = np.random.default_rng(seed)
    bootstrap = np.empty(5000)
    for i in range(len(bootstrap)):
        draw = rng.integers(0, len(unique), len(unique))
        bootstrap[i] = sums[draw].sum() / counts[draw].sum()
    extreme = 0
    for start in range(0, 19999, 100):
        signs = rng.integers(0, 2, (min(100, 19999 - start), len(unique)), dtype=np.int8) * 2 - 1
        null = signs.astype(np.float64) @ sums / len(delta)
        extreme += int((np.abs(null) >= abs(effect) - 1e-15).sum())
    return {"delta_ndcg": effect, "ci95": np.quantile(bootstrap, [.025, .975]).tolist(),
            "p_signflip_two_sided": (1 + extreme) / 20000,
            "feeds": len(delta), "user_clusters": len(unique),
            "improved_feeds": int((delta > 0).sum()), "degraded_feeds": int((delta < 0).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h1", type=Path, required=True, help="H1 all-feed metrics Parquet")
    parser.add_argument("--h2", type=Path, required=True, help="H2 all-feed metrics Parquet")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tables = {"near_tie_reranker": pl.read_parquet(args.h1), "history_representation": pl.read_parquet(args.h2)}
    names = {"near_tie_reranker": ("baseline_ndcg", "candidate_ndcg"),
             "history_representation": ("control_ndcg", "h2_ndcg")}
    metadata = None
    records = []
    for name, table in tables.items():
        if len(table) != 6880 or table["feed_id"].n_unique() != len(table):
            raise ValueError("Expected all 2069 tuning and 4811 late feeds once each")
        current = table.select(pl.col("feed_id", "user_cluster").cast(pl.Int64), pl.col("tuning").cast(pl.Boolean)).sort("feed_id")
        if metadata is not None and not metadata.equals(current):
            raise ValueError("Hypotheses use different feed, user-cluster, or split metadata")
        metadata = current
        base, candidate = names[name]
        if not table.select(pl.all_horizontal(pl.col(base, candidate).is_finite().fill_null(False)).all()).item():
            raise ValueError("Nonfinite per-feed metric")
        for split, flag, count in (("tuning", True, 2069), ("late", False, 4811)):
            part = table.filter(pl.col("tuning") == flag)
            if len(part) != count:
                raise ValueError("Chronological split size changed")
            record = {"hypothesis": name, "split": split,
                      "baseline_ndcg": float(part[base].mean()), "candidate_ndcg": float(part[candidate].mean()),
                      **paired_statistics(part[candidate].to_numpy() - part[base].to_numpy(), part["user_cluster"].to_numpy())}
            if name == "history_representation":
                record["main_three_seed_ndcg_reference"] = float(part["main_ndcg"].mean())
            records.append(record)
    hypotheses = list(tables)
    replication_p = [max(row["p_signflip_two_sided"] for row in records if row["hypothesis"] == name)
                     for name in hypotheses]
    decisions = []
    for name, raw, adjusted in zip(hypotheses, replication_p, holm(replication_p)):
        rows = [r for r in records if r["hypothesis"] == name]
        positive = all(row["delta_ndcg"] > 0 for row in rows)
        decisions.append({"hypothesis": name, "replicability_p_max": raw, "p_holm_two_hypotheses": float(adjusted),
                          "positive_on_both_slices": positive,
                          "passes_exploratory_screen": bool(positive and adjusted <= .05)})
    report = {"state": "completed", "primary_comparisons": {
        "near_tie_reranker": "OOF-trained correction versus the exact main three-seed ensemble",
        "history_representation": "Two-seed augmented ensemble versus the matched two-seed control; main ensemble is a secondary reference"},
        "statistics": records, "decisions": decisions,
        "inference": {"bootstrap_samples": 5000, "signflip_samples": 19999, "seed": 666,
                      "confidence_intervals": "Marginal 95% user-cluster bootstrap intervals",
                      "multiple_comparisons": "Holm over two max(tuning p, late p) tests; positive effect required on both slices"},
        "limitations": ["Late data have been reused in prior research and hypothesis selection; this is not a pristine confirmatory test.",
                        "Tuning metrics and p values follow model/epoch selection on that slice; the reporting rule does not restore formal error control for the adaptive research campaign.",
                        "Sign-flip p values assume approximate symmetry of user-cluster differences.",
                        "H2 varies fine-tuning seeds from one shared production-pretrained checkpoint.",
                        "No public-leaderboard improvement is inferred from local results."],
        "inputs": [{"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in (args.h1, args.h2)],
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    pl.DataFrame([{**{k: v for k, v in row.items() if k != "ci95"},
                   "ci95_low": row["ci95"][0], "ci95_high": row["ci95"][1]} for row in records]).write_csv(args.output / "statistics.csv")
    print(json.dumps({"state": "completed", "decisions": decisions}), flush=True)


if __name__ == "__main__":
    main()

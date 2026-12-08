"""Independently replay reported winners using physical exchanges of archived r02 ranks."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from evaluate import ranking_metrics


SEEDS = (42, 666)
GROUPS = ("42", "666", "mean")
ARMS = ("base", "real_scalar", "real_vector", "shuffled_vector")


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def equal(actual, expected, description):
    if actual != expected:
        raise ValueError(f"{description}: {actual!r} != {expected!r}")


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


def verify_training(build_path, predictions, report):
    build = read(build_path)
    remote = read(predictions / "kaggle-receipt.json")
    for field in ("dataset", "kernel", "inputs", "sources", "seeds"):
        equal(remote[field], build[field], f"Kaggle build {field}")
    equal(build["seeds"], list(SEEDS), "requested seeds")
    for source, expected in build["sources"].items():
        equal(sha(Path(__file__).parent / source), expected, f"source {source}")
    training = {}
    for seed in SEEDS:
        for ext in ("json", "npz"):
            name = f"seed-{seed}.{ext}"
            equal(sha(predictions / name), remote["outputs"][name], f"downloaded {name}")
        equal(report["results"][str(seed)]["prediction_sha256"], remote["outputs"][f"seed-{seed}.npz"],
              "evaluated predictions")
        meta = read(predictions / f"seed-{seed}.json")
        for key, value in {"seed": seed, "device": "cuda", "epochs": 4, "batch_size": 256,
                           "learning_rate": 0.001, "weight_decay": 0.01, "optimizer": "AdamW",
                           "same_user_donors": 0, "same_stratum_fraction": 1.0}.items():
            equal(meta[key], value, f"training {seed} {key}")
        true, placebo = meta["arms"]["real"], meta["arms"]["shuffled"]
        for key in ("updates", "example_order_sha256", "initial_parameters_sha256"):
            equal(true[key], placebo[key], f"paired {seed} {key}")
        for arm in (true, placebo):
            equal(arm["updates"], 4 * ((meta["p_fit"] + 255) // 256), "total updates")
            equal(len(arm["train_log_loss_by_epoch"]), 4, "completed epochs")
        training[str(seed)] = {"train_rows_sha256": meta["train_rows_sha256"],
                               "prediction_sha256": remote["outputs"][f"seed-{seed}.npz"],
                               "updates_per_arm": true["updates"]}
    equal(training["42"]["train_rows_sha256"], training["666"]["train_rows_sha256"], "P training roster")
    return training


def audit(pairs, results, predictions, build, output):
    frozen, report = read(pairs / "prepared.json"), read(results / "results.json")
    equal(sha(pairs / "pairs.npz"), frozen["pairs_sha256"], "frozen rows/pairs")
    equal(sha(pairs / "candidate-keys.parquet"), frozen["keys_sha256"], "frozen candidate pool")
    equal(report["input"], frozen, "evaluated frozen inputs")
    equal(sha(results / "per_feed.parquet"), report["per_feed_sha256"], "per-feed table")
    training = verify_training(build, predictions, report)
    view = pl.read_parquet(results / "per_feed.parquet").sort("feed_id")
    with np.load(pairs / "pairs.npz", allow_pickle=False) as z:
        feed, item, label, base, widths, ids, wave = [z[k] for k in ("feed", "item", "y", "base", "widths", "ids", "wave")]
        allowed = set(zip(feed[z["other"]].tolist(), item[z["other"]].tolist()))
    np.testing.assert_array_equal(view["feed_id"].to_numpy(), ids[wave != 0])
    np.testing.assert_array_equal(view["wave"].to_numpy(), wave[wave != 0])

    audited = {}
    for index, name, n in ((1, "early", 844), (2, "late", 2015)):
        rows = np.repeat(wave == index, widths)
        f, i, y, score = [v[rows] for v in (feed, item, label, base)]
        sub = view.filter(pl.col("wave") == index)
        keys = list(zip(f.tolist(), i.tolist()))
        lookup = {k: p for p, k in enumerate(keys)}
        equal(len(lookup), len(f), "unique (feed_id,item_id)")
        size = widths[wave == index]
        leaders = np.flatnonzero(score == np.repeat(size, size))
        equal(len(leaders), n, "one r02 leader per held feed")
        np.testing.assert_array_equal(f[leaders], sub["feed_id"].to_numpy())
        np.testing.assert_array_equal(i[leaders], sub["r02_winner"].to_numpy())
        np.testing.assert_array_equal(y[leaders], sub["r02_positive_top"].to_numpy())
        baseline = ranking_metrics(f, y, score)["ndcg"]
        close(baseline, sub["r02_ndcg"].mean())
        audited[name] = {"feeds": n, "candidate_rows": len(f), "r02": baseline, "groups": {}}
        for group in GROUPS:
            summary = report["results"][group]["splits"][name]
            equal(summary["feeds"], n, "slice feeds")
            equal(summary["r02_positive_top"], int(y[leaders].sum()), "r02 positive top")
            close(summary["r02_ndcg"], baseline)
            computed = {}
            for arm in ARMS:
                prefix = f"{group}_{arm}_"
                chosen_keys = list(zip(f[leaders].tolist(), sub[prefix + "winner"].to_list()))
                chosen = np.asarray([lookup[k] for k in chosen_keys])
                if any(k not in allowed for k, changed in zip(chosen_keys, chosen != leaders) if changed):
                    raise ValueError("A new winner is absent from the frozen proposals")
                mutated = score.copy()
                mutated[leaders], mutated[chosen] = score[chosen], score[leaders]
                np.testing.assert_array_equal(np.sort(chosen), np.flatnonzero(mutated == np.repeat(size, size)))
                ndcg = ranking_metrics(f, y, mutated)["ndcg"]
                before, after = y[leaders], y[chosen]
                np.testing.assert_array_equal(after, sub[prefix + "top"].to_numpy())
                counts = {"exchanges": int((chosen != leaders).sum()), "fixed": int(((before == 0) & (after == 1)).sum()),
                          "spoiled": int(((before == 1) & (after == 0)).sum()), "positive_top": int(after.sum())}
                ref = summary["arms"][arm]
                for key, val in counts.items():
                    equal(val, ref[key], f"{group}/{arm}/{name}/{key}")
                close(ndcg, ref["ndcg"])
                close(ndcg, sub[prefix + "ndcg"].mean())
                close(ndcg - baseline, ref["vs_r02"]["delta_ndcg"])
                close(counts["positive_top"] / n, ref["positive_top_fraction"])
                computed[arm] = {**counts, "ndcg": ndcg, "delta_ndcg": ndcg - baseline}
            audited[name]["groups"][group] = computed
    receipt = {"verified_arm_slice_rows": len(ARMS) * len(GROUPS) * len(audited), "training": training,
               "per_feed_sha256": report["per_feed_sha256"], "slices": audited}
    output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(f"Verified {receipt['verified_arm_slice_rows']} reports against physical exchanges", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("pairs", "results", "predictions", "build", "output"):
        parser.add_argument("--" + field, required=True, type=Path)
    audit(**vars(parser.parse_args()))

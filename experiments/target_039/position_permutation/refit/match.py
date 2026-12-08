"""Pair every sealed selected feed with a distinct random train control."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import linear_sum_assignment


HERE = Path(__file__).resolve().parent
TRAIN = Path("/tmp/avito-ml-cup-2026/prep-r01-output/features/train")
SEED = 20261120


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def candidates():
    experiment = HERE.parent
    manifest = json.loads((experiment / "selection.json").read_text())
    sealed = experiment / manifest["feed_list"]
    evaluated = experiment / "per_feed.parquet"
    if (digest(sealed) != manifest["sha256"] or
            digest(evaluated) != json.loads((experiment / "results.json").read_text())["per_feed_sha256"]):
        raise ValueError("Unexpected experiment roster")
    roster = pl.read_parquet(evaluated, columns=["feed_id", "user_id", "timestamp", "size", "conservative"])
    roster = roster.filter(pl.col("size") >= 120)
    selected = roster.filter(pl.col("conservative")).select("feed_id", "size", "timestamp").sort("feed_id")
    if not selected.equals(pl.read_parquet(sealed, columns=selected.columns).sort("feed_id")):
        raise ValueError("Input selection differs from sealed file")
    labels = []
    for path in sorted(TRAIN.glob("*.parquet")):
        shard = int(path.name.split("-")[1])
        part = (pl.scan_parquet(path).filter(pl.col("feed_size") >= 120)
                .group_by("feed_id").agg(pl.len().alias("raw_size"), pl.col("target").cast(pl.Int32).sum().alias("positives"))
                .with_columns(pl.lit(shard, dtype=pl.Int32).alias("shard")).collect())
        labels.append(part)
    result = roster.join(pl.concat(labels), on="feed_id", how="left", validate="1:1").sort("feed_id")
    if result.null_count().to_numpy().any() or not (result["size"] == result["raw_size"]).all() or len(selected) != 19223:
        raise ValueError("Training labels do not cover all selected and eligible feeds")
    if result.filter(pl.col("conservative"))["positives"].sum() != manifest["post_selection_positives"]:
        raise ValueError("The selected positive count changed")
    return result


def build_pairs(roster):
    rng = np.random.default_rng(SEED)
    size, pos, flags = (roster[k].to_numpy() for k in ("size", "positives", "conservative"))
    size, pos = size.astype(np.int64), pos.astype(np.int64)
    # Within equally good matches use a random order independent of feed or donor identity.
    cells = defaultdict(lambda: ([], []))
    for i in rng.permutation(len(roster)):
        cells[(pos[i], size[i])][int(not flags[i])].append(i)
    pending_by_positives = defaultdict(lambda: ([], []))
    pairs = []
    for (p, _), (left, right) in sorted(cells.items()):
        n = min(len(left), len(right))
        pairs.extend(zip(left[:n], right[:n], strict=True))
        pending_by_positives[p][0].extend(left[n:])
        pending_by_positives[p][1].extend(right[n:])
    exact_count = len(pairs)
    spill_left, spill_right = [], []
    for left, right in pending_by_positives.values():
        li, ri = rng.permutation(np.array(left, dtype=int)), rng.permutation(np.array(right, dtype=int))
        distance = np.abs(size[li, None] - size[ri])
        a, b = linear_sum_assignment(distance)
        pairs.extend(zip(li[a], ri[b], strict=True))
        spill_left.extend(np.delete(li, a))
        spill_right.extend(np.delete(ri, b))
    same_count = len(pairs)
    li, ri = rng.permutation(np.array(spill_left, dtype=int)), rng.permutation(np.array(spill_right, dtype=int))
    # Three engagement counts have no available control. Give priority to the closest
    # observed number of positives, then minimize total absolute list-length difference.
    distance = np.abs(size[li, None] - size[ri])
    dominance = len(li) * int(size.max()) + 1
    loss = dominance * np.abs(pos[li, None] - pos[ri]) + distance
    a, b = linear_sum_assignment(loss)
    pairs.extend(zip(li[a], ri[b], strict=True))
    li, ri = np.asarray(pairs, dtype=int).T
    if len(np.unique(li)) != flags.sum() or len(np.unique(ri)) != len(li) or not flags[li].all() or flags[ri].any():
        raise ValueError("Repeated or incorrect training feed")
    cols = ["feed_id", "size", "positives", "timestamp", "user_id", "shard"]
    output = pl.concat([roster[idx].select(pl.col(cols).name.prefix(prefix + "_"))
                        for idx, prefix in ((li, "selected"), (ri, "control"))], how="horizontal")
    return output.sort("selected_feed_id"), exact_count, same_count


def main():
    roster = candidates()
    pairs, exact, same = build_pairs(roster)
    size = pairs["control_size"].cast(pl.Int64) - pairs["selected_size"].cast(pl.Int64)
    p = pairs["control_positives"] - pairs["selected_positives"]
    if (p == 0).sum() != same or ((size == 0) & (p == 0)).sum() != exact:
        raise ValueError("Mismatch between matching stages and resulting pairs")
    out = HERE / "pairs.parquet"
    pairs.write_parquet(out, compression="zstd")
    report = {
        "selected_source_sha256": digest(HERE.parent / "training_feeds.parquet"),
        "pool": "Held later train feeds, no known randomized-val users, distinct original positions, at least 120 candidates.",
        "selection": "Random sample without replacement among equally matched other feeds. Maximize exact (size, positives) pairs first, then same positives with least absolute length difference. Cases without an available positive count use minimum total absolute positive difference first and length difference second.",
        "seed": SEED, "pool_size": len(roster), "available_disjoint_controls": len(roster) - len(pairs),
        "n_pairs": len(pairs), "exact_size_and_positives": exact, "same_positives_including_exact": same,
        "absolute_size_diff": {"mean": size.abs().mean(), "p95": size.abs().quantile(.95), "max": size.abs().max()},
        "absolute_positives_diff": {"sum": p.abs().sum(), "max": p.abs().max()},
        "rare_positive_pairs": pairs.filter(p != 0).select("selected_feed_id", "control_feed_id", "selected_size",
                    "control_size", "selected_positives", "control_positives").to_dicts(),
        "pairs_sha256": digest(out),
    }
    for arm in ("selected", "control"):
        report[arm] = {key: pairs[f"{arm}_{key}"].sum() for key in ("size", "positives")}
    (HERE / "matching.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

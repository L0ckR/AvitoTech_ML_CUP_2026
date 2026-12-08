"""Audit prospective-history alignment for production-only hindsight labels."""

import json
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import fisher_exact

HERE = Path(__file__).resolve().parent
TRAIN = Path("/tmp/avito-ml-cup-2026/neural-raw/train/impressions")
HISTORY = ("history__item_id", "history__event_type", "history__event_source")
ITEM = ("item_id", "category_id", "pos", "target", *(f"f{i}" for i in range(1, 6)))
HORIZON = 86400
ANCHOR_WIDTH = 8


def collect():
    files = sorted(TRAIN.glob("*.parquet"))
    source = pl.scan_parquet(files, include_file_paths="shard")
    known = (
        source.select("feed_id", "user_id", "timestamp", "shard")
        .filter(pl.col("user_id") > 0)
        .sort("user_id", "timestamp", "feed_id")
        .collect()
    )
    rows = known.iter_rows()
    pairs = []
    for former, later in pairwise(rows):
        old_feed, old_user, old_at, old_shard = former
        next_feed, next_user, next_at, next_shard = later
        if old_user != next_user:
            continue
        gap = next_at - old_at
        if 0 < gap <= HORIZON:
            pairs.append(
                {
                    "user": old_user,
                    "first": old_feed,
                    "next": next_feed,
                    "next_at": next_at,
                    "gap": gap,
                    "same_shard": old_shard == next_shard,
                }
            )
    ids = sorted({row[k] for row in pairs for k in ("first", "next")})
    selected = (
        source.filter(pl.col("feed_id").is_in(ids))
        .select("feed_id", *ITEM, *HISTORY)
        .collect()
    )
    feed = {row["feed_id"]: row for row in selected.iter_rows(named=True)}
    assert len(feed) == len(ids)
    info = {
        "parts": len(files),
        "known_train_feeds": len(known),
        "known_train_users": known["user_id"].n_unique(),
    }
    return pairs, feed, info


def history(row):
    return tuple(zip(*(row[name] for name in HISTORY), strict=True))


def anchored_prefix(before, after):
    key = before[:ANCHOR_WIDTH]
    valid_ids = {item for item, _, _ in key if item > 0}
    if len(key) < ANCHOR_WIDTH or len(valid_ids) < 3:
        return None
    matches = [
        i
        for i in range(len(after) - ANCHOR_WIDTH + 1)
        if after[i : i + ANCHOR_WIDTH] == key
    ]
    if len(matches) != 1:
        return None
    return after[: matches[0]]


def seen_in(events, prior):
    examples = defaultdict(list)
    for item, kind, source in events:
        if item > 0 and item not in prior:
            examples[item].append((kind, source))
    return dict(examples)


def matches_in(old, recovered):
    ids, category, pos, y, *f = [np.asarray(old[col]) for col in ITEM]
    scores = np.nan_to_num(np.asarray(f, dtype=np.float32).T)
    possible = ids > 0
    same = np.isin(ids, list(recovered)) & possible
    matched = []
    for i in np.flatnonzero(possible & (y == 1)):
        competitors = np.flatnonzero(possible & (category == category[i]) & (y == 0))
        if not len(competitors):
            continue
        distance = np.abs(np.log1p(pos[competitors]) - np.log1p(pos[i]))
        distance += np.abs(scores[competitors] - scores[i]).mean(1)
        rival = competitors[np.argmin(distance)]
        matched.append((int(same[i]), int(same[rival])))
    labels = []
    for index in np.flatnonzero(same):
        events = recovered[int(ids[index])]
        first_type, first_source = events[-1]
        labels.append(
            {
                "item_id": int(ids[index]),
                "pos": int(pos[index]),
                "category": int(category[index]),
                "y": int(y[index]),
                "first_type": first_type,
                "first_source": first_source,
                "later_events": len(events),
                "multiple_types": len({kind for kind, _ in events if kind > 0}) >= 2,
                "multiple_sources": len({source for _, source in events if source > 0})
                >= 2,
            }
        )
    return {
        "candidate_rows_y1": int((possible & (y == 1)).sum()),
        "candidate_rows_y0": int((possible & (y == 0)).sum()),
        "recovered": labels,
        "matched": matched,
    }


def bootstrap_rate_difference(rows):
    summaries = defaultdict(lambda: np.zeros(3))
    for pair in rows:
        if not pair["matched"]:
            continue
        hit = np.asarray(pair["matched"])
        summaries[pair["user"]] += [len(hit), hit[:, 0].sum(), hit[:, 1].sum()]
    if not summaries:
        return {"pairs": 0}
    table = np.stack(list(summaries.values()))
    n, p, neg = table.sum(0)
    rng = np.random.default_rng(679)
    counts = table[rng.integers(len(table), size=(5000, len(table)))].sum(1)
    difference = (counts[:, 1] - counts[:, 2]) / counts[:, 0]
    return {
        "pairs": int(n),
        "paired_users": len(table),
        "positive_recovery": p / n,
        "matched_negative_recovery": neg / n,
        "difference": (p - neg) / n,
        "ci95": np.quantile(difference, [0.025, 0.975]).tolist(),
    }


def profile(recovered, label):
    chosen = [row for row in recovered if row["y"] == label]
    return {
        "rows": len(chosen),
        "users": len({row["user"] for row in chosen}),
        "multi_type": sum(row["multiple_types"] for row in chosen),
        "multi_source": sum(row["multiple_sources"] for row in chosen),
        "first_types": dict(Counter(row["first_type"] for row in chosen)),
        "first_sources": dict(Counter(row["first_source"] for row in chosen)),
        "median_events": float(np.median([row["later_events"] for row in chosen]))
        if chosen
        else None,
    }


def aggregate(pairs, parts):
    anchored = [row for row in pairs if row["anchored"]]
    recovered = [item for pair in anchored for item in pair["recovered"]]
    positive, other = [profile(recovered, y) for y in (1, 0)]
    pos, neg = [sum(row[f"candidate_rows_y{y}"] for row in anchored) for y in (1, 0)]
    cross = sum(not row["same_shard"] for row in pairs)
    mult = {
        True: 512 / parts,
        False: 512 * 511 / (parts * (parts - 1)),
    }
    if positive["rows"] and other["rows"]:
        counts = [
            [x["multi_type"], x["rows"] - x["multi_type"]] for x in (positive, other)
        ]
        p = float(fisher_exact(counts).pvalue)
    else:
        p = None
    return {
        "adjacent_pairs": len(pairs),
        "adjacent_cross_shard_pairs": cross,
        "adjacent_same_shard_pairs": len(pairs) - cross,
        "users": len({row["user"] for row in pairs}),
        "anchored_pairs": len(anchored),
        "anchored_cross_shard_pairs": sum(not row["same_shard"] for row in anchored),
        "anchors_with_nonempty_prefix": sum(
            row["prefix_length"] > 0 for row in anchored
        ),
        "candidate_rows_y1": pos,
        "candidate_rows_y0": neg,
        "profiles": {"known_positive": positive, "originally_zero": other},
        "multitype_fisher_p_descriptive": p,
        "recovery_fraction_y1": positive["rows"] / pos if pos else None,
        "recovery_fraction_y0": other["rows"] / neg if neg else None,
        "matched_same_feed": bootstrap_rate_difference(anchored),
        "cross_user_placebo": {
            "pairs": sum("placebo_recovered" in row for row in anchored),
            "real_hits_on_eligible_pairs": sum(
                len(row["recovered"]) for row in anchored if "placebo_recovered" in row
            ),
            "placebo_hits": sum(row.get("placebo_recovered", 0) for row in anchored),
        },
        "illustrative_weighted_recovered_y0_pair_events": sum(
            mult[row["same_shard"]] for row in recovered if row["y"] == 0
        ),
        "illustrative_weighted_anchored_pairs": sum(
            mult[row["same_shard"]] for row in anchored
        ),
    }


def measure():
    pairs, feeds, info = collect()
    for pair in pairs:
        before = history(feeds[pair["first"]])
        after = history(feeds[pair["next"]])
        addition = anchored_prefix(before, after)
        pair["anchored"] = addition is not None
        if addition is None:
            continue
        pair["prefix"] = addition
        pair["prefix_length"] = len(addition)
        pair["older_items"] = {item for item, _, _ in before if item > 0}
        known = seen_in(addition, pair["older_items"])
        pair.update(matches_in(feeds[pair["first"]], known))
        for item in pair["recovered"]:
            item.update(user=pair["user"], same_shard=pair["same_shard"])
    anchored = [row for row in pairs if row["anchored"] and row["prefix_length"] > 0]
    for row in anchored:
        day = row["next_at"] // HORIZON
        donors = [
            other
            for other in anchored
            if other["user"] != row["user"]
            and other["next_at"] // HORIZON == day
            and other["prefix_length"] >= row["prefix_length"]
        ]
        if donors:
            target = min(
                donors,
                key=lambda x: (
                    x["prefix_length"],
                    abs(row["next_at"] - x["next_at"]),
                    x["next"],
                ),
            )
            fake = seen_in(target["prefix"][: row["prefix_length"]], row["older_items"])
            row["placebo_recovered"] = len(
                matches_in(feeds[row["first"]], fake)["recovered"]
            )
    bounds = {
        "within_1h": (0, 3600),
        "1h_to_6h": (3600, 21600),
        "6h_to_24h": (21600, HORIZON),
    }
    slices = {
        name: aggregate(
            [row for row in pairs if low < row["gap"] <= high], info["parts"]
        )
        for name, (low, high) in bounds.items()
    }
    return {
        "source": info,
        "slices": slices,
        "all_within_24h": aggregate(pairs, info["parts"]),
    }


if __name__ == "__main__":
    out = measure()
    (HERE / "results.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(out["all_within_24h"]))

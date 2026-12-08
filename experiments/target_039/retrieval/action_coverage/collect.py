"""Count production positives with a typed event in the next aligned history."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import date
from io import BytesIO
import json
import os
from pathlib import Path
from zipfile import ZipFile

os.environ.setdefault("POLARS_MAX_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import polars as pl

HORIZON = 3600
DAY = 86400
ANCHOR_WIDTH = 8
OFFICIAL_PARTS = 512
OFFICIAL_FEEDS = 3_151_208
ARCHIVE_PREFIX = "competition/train/impressions/"
HISTORY = ("history__item_id", "history__event_type", "history__event_source")
ITEM = ("item_id", "category_id", "pos", "target", *(f"f{i}" for i in range(1, 6)))
METADATA = ("feed_id", "user_id", "timestamp")
COHORTS = ("positive", "negative", "strict_negative")


class Shards:
    def __init__(self, paths, archive=None):
        self.paths = paths
        self.archive = archive

    def read(self, index, columns):
        path = self.paths[index]
        raw = path if self.archive is None else BytesIO(self.archive.read(path))
        return pl.read_parquet(raw, columns=list(columns))


def positive_counts(frame):
    row_counts = frame.select("user_id", pl.col("target").list.sum().alias("n"))
    counts = (
        frame.select("feed_id", "user_id", "item_id", "target")
        .explode("item_id", "target")
        .filter((pl.col("target") == 1) & (pl.col("item_id") > 0))
        .select("feed_id", "user_id", "item_id")
        .unique()
    )
    return {
        "all_labeled_positive_rows": int(row_counts["n"].sum()),
        "known_user_labeled_positive_rows": int(row_counts.filter(pl.col("user_id") > 0)["n"].sum()),
        "distinct_positive_known_item_pair": counts.height,
        "distinct_positive_known_user_and_item_pair": counts.filter(pl.col("user_id") > 0).height,
    }


def first_pass(source):
    metadata = []
    totals = Counter()
    for index in range(len(source.paths)):
        frame = source.read(index, (*METADATA, "item_id", "target"))
        totals.update(positive_counts(frame))
        metadata.append(frame.select(*METADATA, pl.lit(index, dtype=pl.UInt16).alias("shard")))
        if (index + 1) % 64 == 0 or index + 1 == len(source.paths):
            print(json.dumps({"pass": "metadata", "shards": index + 1}), flush=True)
    all_feeds = pl.concat(metadata)
    unique = all_feeds["feed_id"].n_unique()
    if all_feeds.height != unique:
        raise ValueError("Production feed IDs must be unique across selected shards")
    if source.archive is not None and (len(source.paths), unique) != (OFFICIAL_PARTS, OFFICIAL_FEEDS):
        raise ValueError(f"Expected {OFFICIAL_PARTS} official shards and {OFFICIAL_FEEDS} unique feeds")
    report = {"parts": len(source.paths), "feeds": all_feeds.height, "unique_feed_ids": unique, **totals}
    return all_feeds, report


def find_pairs(metadata):
    known = (
        metadata.filter(pl.col("user_id") > 0)
        .with_columns(pl.len().over("user_id", "timestamp").alias("tie_count"))
        .sort("user_id", "timestamp", "feed_id")
    )
    pair = (
        known.with_columns(*(pl.col(k).shift(-1).alias(f"next_{k}") for k in (*METADATA, "shard", "tie_count")))
        .filter(pl.col("user_id") == pl.col("next_user_id"))
        .with_columns((pl.col("next_timestamp") - pl.col("timestamp")).alias("gap"))
        .filter(pl.col("gap").is_between(1, HORIZON))
        .select(
            pl.col("feed_id").alias("first"), pl.col("next_feed_id").alias("next"),
            pl.col("user_id").alias("user"), pl.col("timestamp").alias("at"),
            pl.col("next_timestamp").alias("next_at"), "gap", "shard", "next_shard",
            (pl.col("shard") == pl.col("next_shard")).alias("same_shard"),
            ((pl.col("tie_count") != 1) | (pl.col("next_tie_count") != 1)).alias("tied_endpoint"),
        )
    )
    return pair.to_dicts(), {
        "known_feeds": known.height,
        "known_users": known["user_id"].n_unique(),
        "within_hour_pairs_before_tie_exclusion": pair.height,
        "pairs_with_tied_endpoint": int(pair["tied_endpoint"].sum()),
        "train_timestamp_min": known["timestamp"].min(),
        "train_timestamp_max": known["timestamp"].max(),
    }


def history(row):
    return tuple(zip(*(row[name] for name in HISTORY), strict=True))


def anchored_prefix(before, after):
    key = before[:ANCHOR_WIDTH]
    if len(key) < ANCHOR_WIDTH or len({item for item, _, _ in key if item > 0}) < 3:
        return None
    matches = [i for i in range(len(after) - ANCHOR_WIDTH + 1) if after[i : i + ANCHOR_WIDTH] == key]
    return after[: matches[0]] if len(matches) == 1 else None


def seen_in(events, prior):
    found = defaultdict(list)
    for item, action, channel in events:
        if item > 0 and item not in prior:
            found[item].append((action, channel))
    return found


def candidate_groups(feed):
    ids, categories, pos, labels, *features = (np.asarray(feed[k]) for k in ITEM)
    real = ids > 0
    positive_anchors = np.flatnonzero(real & (labels == 1))
    positives = np.unique(ids[positive_anchors])
    strictly_negative = real & ~np.isin(ids, positives) & (labels == 0)
    # A lower position number is within the interval reached by a known positive.
    if len(positive_anchors):
        reachable = strictly_negative & (pos <= pos[positive_anchors].max())
    else:
        reachable = np.zeros_like(strictly_negative)
    strict = np.unique(ids[reachable])
    all_negative = np.unique(ids[strictly_negative])
    one_positive = [int(positive_anchors[np.flatnonzero(ids[positive_anchors]==item)[0]]) for item in positives]
    values = np.nan_to_num(np.asarray(features, dtype=np.float32).T)
    contrasts = []
    for idx in one_positive:
        same = np.flatnonzero(reachable & (categories == categories[idx]))
        if not len(same):
            continue
        distance = np.abs(np.log1p(pos[same]) - np.log1p(pos[idx])) + np.abs(values[same]-values[idx]).mean(1)
        chosen = same[np.argmin(distance)]
        contrasts.append((int(ids[idx]), int(ids[chosen])))
    return set(positives), set(all_negative), set(strict), contrasts


def typed_summary(rows):
    first_type = Counter(events[-1][0] for _,_,events in rows)
    first_source = Counter(events[-1][1] for _,_,events in rows)
    first_both = Counter(f'{events[-1][0]}:{events[-1][1]}' for _,_,events in rows)
    return {'items':len(rows), 'users':len({u for u,_,_ in rows}),
            'unique_items':len({i for _,i,_ in rows}),
            'unique_users_with_item':len({(u,i) for u,i,_ in rows}),
            'has_known_type_and_source':sum(any(k>0 and s>0 for k,s in events) for _,_,events in rows),
            'first_known_type_and_source':sum(events[-1][0]>0 and events[-1][1]>0 for _,_,events in rows),
            'first_type_above_1':sum(events[-1][0]>1 for _,_,events in rows),
            'first_source_above_1':sum(events[-1][1]>1 for _,_,events in rows),
            'has_type_above_1':sum(any(k>1 for k,_ in events) for _,_,events in rows),
            'has_source_above_1':sum(any(s>1 for _,s in events) for _,_,events in rows),
            'multiple_types':sum(len({k for k,_ in events if k>0})>1 for _,_,events in rows),
            'multiple_sources':sum(len({s for _,s in events if s>0})>1 for _,_,events in rows),
            'first_type_counts':dict(first_type), 'first_source_counts':dict(first_source),
            'first_type_source_table':dict(first_both),
            'all_type_values': sorted({k for _,_,events in rows for k,_ in events}),
            'all_source_values': sorted({s for _,_,events in rows for _,s in events})}



def load_snapshots(source, pairs):
    by_shard = defaultdict(set)
    first = set()
    for row in pairs:
        if row["tied_endpoint"]:
            continue
        by_shard[row["shard"]].add(row["first"])
        by_shard[row["next_shard"]].add(row["next"])
        first.add(row["first"])
    histories = {}
    candidates = {}
    for count, (shard, feeds) in enumerate(sorted(by_shard.items()), start=1):
        selected = source.read(shard, ("feed_id", *ITEM, *HISTORY)).filter(
            pl.col("feed_id").is_in(pl.Series(sorted(feeds), dtype=pl.Int32).implode())
        )
        if selected.height != len(feeds):
            raise ValueError("Paired feed histories are missing from their original shard")
        for row in selected.iter_rows(named=True):
            key = row["feed_id"]
            histories[key] = history(row)
            if key in first:
                candidates[key] = candidate_groups(row)
        if count % 64 == 0 or count == len(by_shard):
            print(json.dumps({"pass": "paired_histories", "shards": count, "requested_shards": len(by_shard)}), flush=True)
    return histories, candidates


def align(pairs, snapshots, candidates):
    anchored = []
    for row in pairs:
        if row["tied_endpoint"]:
            continue
        before = snapshots[row["first"]]
        after = snapshots[row["next"]]
        prefix = anchored_prefix(before, after)
        if prefix is None:
            continue
        previous = {item for item, _, _ in before if item > 0}
        recent = seen_in(prefix, previous)
        positive, negative, strict, comparison = candidates[row["first"]]
        anchored.append({
            **row, "prefix": prefix, "past": previous, "recent": recent,
            "positive": positive, "negative": negative, "strict_negative": strict,
            "matched": [(a in recent, b in recent) for a, b in comparison],
        })
    return anchored


def distinct_leading_users(records):
    winners = []
    for row in records:
        if winners and winners[0]["user"] == row["user"]:
            continue
        winners.append(row)
        if len(winners) == 2:
            break
    return tuple(winners)


class TimedDonors:
    """Find the same donor as a full distance sort without scanning other users."""

    def __init__(self, rows):
        buckets = defaultdict(list)
        for row in sorted(rows, key=lambda r: (r["next_at"], r["next"])):
            buckets[row["next_at"]].append(row)
        self.times = list(buckets)
        candidates = [distinct_leading_users(matches) for matches in buckets.values()]
        self.previous = self.nearest_on_side(candidates)
        self.following = self.nearest_on_side(candidates[::-1])[::-1]

    @staticmethod
    def nearest_on_side(candidates):
        near = ()
        result = []
        for entries in candidates:
            near = distinct_leading_users((*entries, *near))
            result.append(near)
        return result

    def closest_other_user(self, row):
        at = row["next_at"]
        user = row["user"]
        pivot = bisect_left(self.times, at)
        neighbors = []
        if pivot:
            neighbors.extend(self.previous[pivot - 1])
        if pivot < len(self.times):
            neighbors.extend(self.following[pivot])
        available = (candidate for candidate in neighbors if candidate["user"] != user)
        return min(available, key=lambda x: (abs(x["next_at"] - at), x["next"]), default=None)


def placebos(anchored):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in anchored:
        if row["prefix"]:
            grouped[row["next_at"] // DAY][len(row["prefix"])].append(row)
    pools = {day: {length: TimedDonors(rows) for length, rows in bins.items()} for day, bins in grouped.items()}
    lengths = {day: sorted(bins) for day, bins in pools.items()}
    count = Counter()
    for row in anchored:
        size = len(row["prefix"])
        if not size:
            continue
        day = row["next_at"] // DAY
        options = lengths[day]
        offset = bisect_left(options, size)
        choice = None
        for length in options[offset:]:
            choice = pools[day][length].closest_other_user(row)
            if choice is not None:
                break
        if choice is None:
            continue
        wrong = seen_in(choice["prefix"][:size], row["past"])
        count["pairs"] += 1
        for name in COHORTS:
            count["real_" + name] += len(row[name] & row["recent"].keys())
            count["false_" + name] += len(row[name] & wrong.keys())
    return dict(count)


def bootstrap_rate_difference(anchored):
    users = defaultdict(lambda: np.zeros(3))
    for row in anchored:
        if row["matched"]:
            paired = np.asarray(row["matched"])
            users[row["user"]] += [len(paired), paired[:, 0].sum(), paired[:, 1].sum()]
    if not users:
        return {"pairs": 0}
    table = np.stack(list(users.values()))
    n, positive, negative = table.sum(0)
    rng = np.random.default_rng(679)
    difference = []
    for offset in range(0, 5000, 32):
        batch = min(32, 5000 - offset)
        counts = table[rng.integers(len(table), size=(batch, len(table)))].sum(1)
        difference.extend((counts[:, 1] - counts[:, 2]) / counts[:, 0])
    return {
        "pairs": int(n), "paired_users": len(table),
        "positive_recovery": positive / n,
        "matched_negative_recovery": negative / n,
        "difference": (positive - negative) / n,
        "ci95": np.quantile(difference, [0.025, 0.975]).tolist(),
    }


def recovery(anchored):
    output = {}
    for name in COHORTS:
        seen = []
        eligible = 0
        for row in anchored:
            eligible += len(row[name])
            seen.extend((row["user"], item, row["recent"][item]) for item in sorted(row[name] & row["recent"].keys()))
        output[name] = {
            **typed_summary(seen), "eligible_items": eligible,
            "fraction": len(seen) / eligible if eligible else None,
        }
    return output


def date_name(epoch_day):
    return date.fromordinal(date(1970, 1, 1).toordinal() + epoch_day).isoformat()


def temporal_summary(anchored, pairs, metadata):
    begin = metadata["train_timestamp_min"] // DAY
    final = metadata["train_timestamp_max"] // DAY
    split = (begin + final + 1) // 2
    times = {
        "utc_source_date": {
            date_name(day): [row for row in anchored if row["at"] // DAY == day]
            for day in range(begin, final + 1)
        },
        "utc_chronological_halves": {
            "first": [row for row in anchored if row["at"] // DAY < split],
            "second": [row for row in anchored if row["at"] // DAY >= split],
        },
        "snapshot_gap_seconds": {
            f"{start}_{stop}": [row for row in anchored if start < row["gap"] <= stop]
            for start, stop in ((0, 900), (900, 1800), (1800, HORIZON))
        },
    }
    return {
        "second_half_starts_at_utc": date_name(split),
        **{
            window: {key: {"anchored_pairs": len(rows), "recovery": recovery(rows)} for key, rows in groups.items()}
            for window, groups in times.items()
        },
        "unambiguous_pairs_by_source_date": dict(Counter(date_name(row["at"] // DAY) for row in pairs if not row["tied_endpoint"])),
    }


def collect(source):
    metadata, counts = first_pass(source)
    pairs, pairing = find_pairs(metadata)
    del metadata
    snapshots, candidates = load_snapshots(source, pairs)
    if len(snapshots) != len({row[key] for row in pairs if not row["tied_endpoint"] for key in ("first", "next")}):
        raise ValueError("A required feed snapshot was not loaded")
    anchored = align(pairs, snapshots, candidates)
    del snapshots, candidates
    recovered = recovery(anchored)
    total = counts["distinct_positive_known_user_and_item_pair"]
    return {
        "source": {**counts, **pairing},
        "within_1h": {
            "both_endpoints_unambiguous_pairs": sum(not row["tied_endpoint"] for row in pairs),
            "same_shard_unambiguous_pairs": sum(row["same_shard"] and not row["tied_endpoint"] for row in pairs),
            "distinct_users_with_pair": len({row["user"] for row in pairs if not row["tied_endpoint"]}),
            "anchored_pairs": len(anchored),
            "distinct_anchored_users": len({row["user"] for row in anchored}),
            "anchored_same_shard": sum(row["same_shard"] for row in anchored),
            "nonempty_prefix_pairs": sum(bool(row["prefix"]) for row in anchored),
            "median_gap_seconds_anchored": float(np.median([row["gap"] for row in anchored])) if anchored else None,
            "median_prefix_length": float(np.median([len(row["prefix"]) for row in anchored])) if anchored else None,
            "recovery": recovered,
            "matched_same_feed_recovery": bootstrap_rate_difference(anchored),
            "misaligned_other_user_same_day": placebos(anchored),
            "typed_fraction_of_all_labeled_known_user_item_feeds": recovered["positive"]["has_known_type_and_source"] / total if total else None,
        },
        "temporal_stability": temporal_summary(anchored, pairs, pairing),
    }


def archived_paths(handle):
    candidates = sorted(info.filename for info in handle.infolist() if info.filename.startswith(ARCHIVE_PREFIX) and info.filename.endswith(".parquet"))
    if len(candidates) != OFFICIAL_PARTS or len(set(candidates)) != OFFICIAL_PARTS:
        raise ValueError(f"Expected exactly {OFFICIAL_PARTS} distinct official archive shards")
    return candidates


def main():
    kaggle_input = Path("/kaggle/input")
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--archive", type=Path, help="Complete official competition.zip")
    options.add_argument("--local-manifest", type=Path, help="Checksum-verified local inventory JSON for a smoke run")
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working/action-coverage.json") if kaggle_input.is_dir() else Path("action-coverage.json"))
    args = parser.parse_args()
    if args.local_manifest is not None:
        manifest = json.loads(args.local_manifest.read_text())
        paths = [Path(entry["path"]) for _, entry in sorted(manifest.items())]
        if not paths or len(set(map(Path.resolve, paths))) != len(paths):
            raise ValueError("Local inventory must have a distinct path for every shard")
        result = collect(Shards(paths))
    else:
        archive = args.archive
        if archive is None:
            mounts = sorted(kaggle_input.rglob("competition.zip")) if kaggle_input.is_dir() else []
            if len(mounts) != 1:
                parser.error("pass --archive or --local-manifest, or mount a single official competition.zip")
            archive = mounts[0]
        with ZipFile(archive) as handle:
            result = collect(Shards(archived_paths(handle), archive=handle))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".partial")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output)
    print(json.dumps({"source": result["source"], "anchored_pairs": result["within_1h"]["anchored_pairs"],
                      "typed_positive_items": result["within_1h"]["recovery"]["positive"]["has_known_type_and_source"]}), flush=True)


if __name__ == "__main__":
    main()

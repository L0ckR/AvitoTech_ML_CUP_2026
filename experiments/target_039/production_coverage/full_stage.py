"""Stage the verified production shards and sample equal-shape coverage pairs."""

from bisect import bisect_right
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import polars as pl

from experiments.target_039.production_coverage.near_natural import (
    DAY, MOSCOW, REPEATS, Recipe, make_quartets, quota_sample, total_variation,
)
from experiments.target_039.production_coverage.plan import read_metadata
from neural_data import FeedData
from neural_prepare import extract_checked
from neural_train import FIT_END


KEYS = ("feed_id", "item_id", "pos")
SHARD_COUNT = 62
HISTORY_LIMIT = 256


def sha256_file(path):
    checksum = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def extract_sources(archive, prepared, raw, names):
    preparation = json.loads((prepared / "preparation.json").read_text())
    train, val = (preparation["splits"][split] for split in ("train", "val"))
    if preparation["state"] != "completed" or train["timestamp_max"] >= val["timestamp_min"]:
        raise ValueError("Need completed chronological preparation")
    selected = {record["part"]: record for record in train["parts"] if record["part"] in names}
    impressions = {f"train/impressions/{name}" for name in names}
    files = impressions | {"train/item_embeddings/data.meta", "train/item_embeddings/data.memmap"}
    records = {record["path"]: record for record in preparation["files"] if record["path"] in files}
    if selected.keys() != set(names) or records.keys() != files:
        raise ValueError("The verified named shards or embedding files are absent from original preparation")
    with ZipFile(archive) as source:
        for number, (path, record) in enumerate(sorted(records.items()), 1):
            checked = extract_checked(source, record["member"], raw / Path(path).relative_to("train"))
            if any(checked[key] != record[key] for key in ("member", "bytes", "crc32")):
                raise ValueError(f"Source differs from the original preparation: {path}")
            if number % 16 == 0 or number == len(records):
                print(json.dumps({"verified_archive_members": number, "total_members": len(records)}), flush=True)
    return preparation, selected, records


def eligible_metadata(paths, prepared, preparation, expected):
    history = read_metadata(paths, history_limit=HISTORY_LIMIT)
    groups = history.group_by("part").agg(
        pl.len().alias("feeds"),
        pl.col("candidates").sum().alias("candidates"),
        pl.col("timestamp").min().alias("timestamp_min"),
        pl.col("timestamp").max().alias("timestamp_max"),
    )
    if {record["part"]: record for record in groups.to_dicts()} != expected:
        raise ValueError("Production feed counts or chronology differ from preparation")
    val_paths = sorted((prepared / "val/impressions").glob("*.parquet"))
    val = pl.scan_parquet(val_paths).select("feed_id", "user_id", "timestamp").collect()
    if (
        (len(val), val["timestamp"].min(), val["timestamp"].max())
        != tuple(preparation["splits"]["val"][key] for key in ("feeds", "timestamp_min", "timestamp_max"))
        or val["feed_id"].n_unique() != len(val)
        or history["timestamp"].max() >= val["timestamp"].min()
    ):
        raise ValueError("Unexpected randomized roster or chronology")
    protected = val.filter((pl.col("timestamp") > FIT_END) & (pl.col("user_id") > 0))["user_id"].unique().implode()
    users = pl.scan_parquet(paths).select("feed_id", "user_id").collect()
    eligible = (
        history.join(users.filter(~pl.col("user_id").is_in(protected)).select("feed_id"), on="feed_id", how="semi")
        .sort("part", "feed_index")
        .with_columns((pl.col("part").rank("dense") - 1).alias("part_index"))
    )
    return eligible, len(history) - len(eligible)


def make_plans(metadata, seeds, exposures, batch_size):
    """Sample one broad support, with independent anchor choice and order by model seed."""
    if batch_size <= 0 or exposures <= 0 or exposures % (REPEATS * batch_size):
        raise ValueError("The exposure budget must fill whole batches in each of four rounds")
    columns = ("candidates", "positives", "history_length", "timestamp", "part_index", "feed_id")
    widths, positives, histories, times, parts, ids = (
        metadata[column].to_numpy().astype(np.int64) for column in columns
    )
    recipe = Recipe(SHARD_COUNT, DAY, 128, DAY)
    candidates = make_quartets(widths, positives, histories, times, parts, ids, recipe)
    if candidates.size < exposures:
        raise ValueError("Not enough matched quartets at the requested width-matched budget")
    quartets, reserved = quota_sample(candidates, widths, times, exposures, "width")
    selected = quartets.ravel()
    if len(np.unique(selected)) != exposures:
        raise ValueError("The broad plan must use a different feed at every exposure")
    for match in (widths, positives, (times + MOSCOW) // DAY, histories // recipe.history_bin):
        if not np.all(match[quartets] == match[quartets[:, :1]]):
            raise ValueError("A quartet lost its exact size, label, date or history-bin match")

    plans = {}
    for seed in seeds:
        rng = np.random.default_rng(np.random.SeedSequence([seed, exposures, SHARD_COUNT]))
        distinct = np.take_along_axis(quartets, np.argsort(rng.random(quartets.shape), axis=1), axis=1)
        wide_rounds, repeat_rounds = [], []
        for quarter in range(REPEATS):
            order = rng.permutation(len(distinct))
            # Match padding by grouping candidate sizes within each round.
            buckets = widths[distinct[order, 0]] // 32
            batched = order[np.argsort(buckets, kind="stable")].reshape(-1, batch_size)
            batched = batched[rng.permutation(len(batched))]
            wide_rounds.append(distinct[batched, quarter])
            repeat_rounds.append(distinct[batched, 0])
        wide, repeat = np.concatenate(wide_rounds), np.concatenate(repeat_rounds)
        if not np.array_equal(wide_rounds[0], repeat_rounds[0]):
            raise ValueError("The first round must share a common data and optimizer trajectory")
        for match in (widths, positives, (times + MOSCOW) // DAY, histories // recipe.history_bin):
            np.testing.assert_array_equal(match[wide], match[repeat])
        wide_ids, repeat_ids = ids[wide], ids[repeat]
        distinct_repeated, multiplicities = np.unique(repeat_ids, return_counts=True)
        if len(distinct_repeated) * REPEATS != exposures or (multiplicities != REPEATS).any():
            raise ValueError("Each repeated feed must appear exactly four times")
        plans[int(seed)] = {
            "wide": wide_ids,
            "repeat": repeat_ids,
            "audit": {
                "steps_per_arm": len(wide),
                "feed_exposures_per_arm": int(wide.size),
                "candidate_exposures_per_arm": int(widths[wide].sum()),
                "positive_exposures_per_arm": int(positives[wide].sum()),
                "wide_shards": int(len(np.unique(parts[wide]))),
                "repeat_shards": int(len(np.unique(parts[repeat]))),
                "wide_distinct_feeds": exposures,
                "repeat_distinct_feeds": int(len(distinct_repeated)),
                "mean_absolute_history_gap": float(np.abs(histories[wide] - histories[repeat]).mean()),
                "mean_absolute_time_gap_hours": float(np.abs(times[wide] - times[repeat]).mean() / 3600),
                **{f"{arm}_schedule_sha256": hashlib.sha256(schedule.astype("<i8").tobytes()).hexdigest()
                   for arm, schedule in (("wide", wide_ids), ("repeat", repeat_ids))},
            },
        }
    report = {
        "eligible_production_feeds": len(metadata),
        "matched_pool_feeds": int(candidates.size),
        "selected_feeds": exposures,
        "selected_candidate_rows": int(widths[selected].sum()),
        "selected_candidate_mean": float(widths[selected].mean()),
        "eligible_candidate_mean": float(widths.mean()),
        "candidate_width_tvd": total_variation(widths, widths[selected]),
        "reserve_quartets": reserved,
    }
    return ids[selected], plans, report


class SelectedFeeds:
    """Address selected feed tensors without making a second full copy."""

    def __init__(self, shards):
        self.shards = shards
        self.ends = np.cumsum([len(shard) for shard in shards], dtype=np.int64).tolist()
        self.ids = np.concatenate([shard.feeds["feed_id"].to_numpy() for shard in shards])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        index = int(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        shard = bisect_right(self.ends, index)
        offset = self.ends[shard - 1] if shard else 0
        return self.shards[shard][index - offset]


def load_selected(path, source_root, raw_subset, feature_path, wanted, prior_table, feature_names, normalization):
    subset = pl.scan_parquet(path).join(wanted.lazy(), on="feed_id", how="semi")
    subset.sink_parquet(raw_subset)
    numeric = pl.scan_parquet(feature_path).join(wanted.lazy(), on="feed_id", how="semi").collect()
    raw_keys = pl.read_parquet(raw_subset, columns=KEYS).explode("item_id", "pos")
    if not raw_keys.select(pl.col(KEYS).cast(pl.Int64)).sort(KEYS).equals(
        numeric.select(pl.col(KEYS).cast(pl.Int64)).sort(KEYS)
    ):
        raise ValueError(f"Prepared features do not match selected raw candidate occurrences in {path.name}")
    ds = FeedData(source_root, history_limit=HISTORY_LIMIT, features=numeric, feature_names=feature_names,
                  prior_table=prior_table, files=[raw_subset])
    if not ds.feeds.select("feed_id").sort("feed_id").equals(wanted.sort("feed_id")):
        raise ValueError(f"The selected feed roster changed during tensor loading in {path.name}")
    ds.set_normalization(normalization)
    return ds


def stage(archive, prepared, work, seeds, exposures, batch_size, *, feature_names, normalization, part_names):
    """Return selected tensor inputs, per-seed pairs indexed into them, and source receipts."""
    archive, prepared, work = Path(archive), Path(prepared), Path(work)
    names = tuple(sorted(part_names))
    seeds = tuple(seeds)
    if len(names) != SHARD_COUNT or len(set(names)) != SHARD_COUNT or any(Path(name).name != name for name in names):
        raise ValueError("Pass the exact 62 verified shard basenames")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Need distinct paired sampling seeds")
    work.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=work, prefix="production-input-") as temporary:
        root = Path(temporary)
        raw = root / "train"
        preparation, expected, records = extract_sources(archive, prepared, raw, names)
        paths = [raw / "impressions" / name for name in names]
        metadata, removed = eligible_metadata(paths, prepared, preparation, expected)
        selected, plans, report = make_plans(metadata, seeds, exposures, batch_size)
        print(json.dumps({"production_selection": report}), flush=True)
        prior_map = prepared / "prior-map.json"
        config = json.loads(prior_map.read_text())
        if config != preparation["prior_map"] or set(config["overrides"]) != set(config["source_parts"]):
            raise ValueError("Prepared prior routing differs from the canonical training manifest")
        table_hashes = {row["path"]:row["sha256"] for row in config["tables"]}

        default = config["default"]
        default_path = prepared / default
        if sha256_file(default_path) != table_hashes[default]:
            raise ValueError("Default prior table differs from original training")
        default_table = pl.read_parquet(default_path)
        used_prior_hashes = {default:table_hashes[default]}
        parts = metadata.filter(pl.col("feed_id").is_in(pl.Series(selected).cast(metadata.schema["feed_id"]).implode()))
        datasets = []
        for path in paths:
            wanted = parts.filter(pl.col("part") == path.name).select("feed_id")
            if not len(wanted):
                continue
            prior = default_table
            override = config["overrides"].get(path.name)
            if override is not None:
                override_path = prepared / override
                if sha256_file(override_path) != table_hashes[override]:
                    raise ValueError(f"Override prior table differs from original training for {path.name}")
                used_prior_hashes[override] = table_hashes[override]
                prior = override_path
            subset = root / "selected.parquet"
            datasets.append(load_selected(path, raw, subset, prepared / "features/train" / path.name,
                                          wanted, prior, feature_names, normalization))
            subset.unlink()
            if len(datasets) % 8 == 0 or path == paths[-1]:
                print(json.dumps({"staged_shards": len(datasets), "staged_feeds": sum(map(len, datasets))}), flush=True)

    data = SelectedFeeds(datasets)
    if not np.array_equal(np.sort(data.ids), np.sort(selected)):
        raise ValueError("Selected and staged feed support differs")
    order = np.argsort(data.ids)
    sorted_ids = data.ids[order]
    for plan in plans.values():
        for arm in ("wide", "repeat"):
            plan[arm] = order[np.searchsorted(sorted_ids, plan[arm])]
    report.update(
        known_held_user_feeds_excluded=removed,
        raw_shards=len(names),
        used_shards=len(datasets),
        prior_map_sha256=sha256_file(prior_map),
        prior_table_sha256=used_prior_hashes,
        archive_source_crc32={path: row["crc32"] for path, row in records.items()},
        paired_plans={seed: plan["audit"] for seed, plan in plans.items()},
    )
    return data, plans, report

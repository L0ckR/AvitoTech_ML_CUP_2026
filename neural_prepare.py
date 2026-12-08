"""Prepare complete raw splits and leakage-safe item priors from the official ZIP."""

import argparse
import hashlib
import json
import shutil
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl

from features import candidate_features
from item_priors import priors_from_impressions


PRIOR_SOURCE_INDICES = (0, 32, 129, 174, 277, 280, 387, 450)


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def extract_checked(archive, member, destination):
    """An existing file is reusable only after checking its size and ZIP CRC."""
    info = archive.getinfo(member)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        size, crc = 0, 0
        with destination.open("rb") as stream:
            for block in iter(lambda: stream.read(16 << 20), b""):
                size += len(block)
                crc = zlib.crc32(block, crc)
        if size != info.file_size or crc != info.CRC:
            raise ValueError(f"Existing file differs from archive: {destination}")
    else:
        temporary = destination.with_suffix(destination.suffix + ".partial")
        size, crc = 0, 0
        try:
            with archive.open(member) as source, temporary.open("wb") as output:
                for block in iter(lambda: source.read(16 << 20), b""):
                    output.write(block)
                    size += len(block)
                    crc = zlib.crc32(block, crc)
            if size != info.file_size or crc != info.CRC:
                raise ValueError(f"Extracted file failed size/CRC validation: {member}")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    return {"member": member, "bytes": info.file_size, "crc32": info.CRC}


def split_counts(paths):
    """Read lightweight columns only, retaining complete-feed coverage counts."""
    per_part, identifiers = [], []
    for path in paths:
        frame = pl.read_parquet(path, columns=["feed_id", "timestamp", "item_id"])
        identifiers.append(frame["feed_id"])
        row = {"part": path.name, "feeds": len(frame),
               "candidates": int(frame["item_id"].list.len().sum()),
               "timestamp_min": int(frame["timestamp"].min()),
               "timestamp_max": int(frame["timestamp"].max())}
        if not row["feeds"] or row["candidates"] < row["feeds"]:
            raise ValueError(f"Empty feeds or candidates in {path}")
        per_part.append(row)
    ids = pl.concat(identifiers)
    if ids.n_unique() != len(ids):
        raise ValueError("Duplicate feed IDs across raw shards")
    return {"feeds": len(ids), "candidates": sum(p["candidates"] for p in per_part),
            "timestamp_min": min(p["timestamp_min"] for p in per_part),
            "timestamp_max": max(p["timestamp_max"] for p in per_part),
            "parts": per_part}


def build_priors(train_paths, output, source_indices=PRIOR_SOURCE_INDICES):
    """Exclude each prior-source shard entirely when that shard is used to train."""
    by_index = {int(path.name.split("-")[1]): path for path in train_paths}
    if len(source_indices) < 2 or len(set(source_indices)) != len(source_indices):
        raise ValueError("At least two distinct prior-source shard indices are required")
    sources = [by_index[index] for index in source_indices]
    priors_root = output / "priors"
    priors_root.mkdir(exist_ok=True)
    prior_map = {"default": "priors/item_priors.parquet", "overrides": {},
                 "source_parts": [path.name for path in sources], "tables": []}
    for omitted in (None, *sources):
        included = [path for path in sources if path != omitted]
        relative = "priors/item_priors.parquet" if omitted is None else f"priors/leave-{omitted.name}"
        table = priors_from_impressions(pl.scan_parquet(included)).sort("item_id")
        if table["item_id"].n_unique() != len(table):
            raise ValueError("Prior table must contain one row per item")
        destination = output / relative
        table.write_parquet(destination, compression="zstd")
        record = {"path": relative, "rows": len(table),
                  "source_parts": [path.name for path in included],
                  "excluded_part": omitted.name if omitted else None,
                  "sha256": hashlib.sha256(destination.read_bytes()).hexdigest()}
        prior_map["tables"].append(record)
        if omitted:
            assert omitted not in included
            prior_map["overrides"][omitted.name] = relative
        print(json.dumps({"prior": relative, "items": len(table), "source_shards": len(included)}), flush=True)
        del table
    if set(prior_map["overrides"]) != set(prior_map["source_parts"]):
        raise AssertionError("Each prior-source shard needs its own excluded-source table")
    write_json(output / "prior-map.json", prior_map)
    return prior_map


def prepare_features(raw_root, paths, output):
    output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((raw_root / "item_embeddings/data.meta").read_text())
    embeddings = np.memmap(raw_root / "item_embeddings/data.memmap", mode="r", dtype=metadata["dtype"],
                           shape=tuple(metadata["shape"]), order=metadata.get("order", "C"))
    rows = 0
    for index, source in enumerate(paths, 1):
        frame = candidate_features(source, embeddings)
        destination = output / source.name
        temporary = destination.with_suffix(destination.suffix + ".partial")
        frame.write_parquet(temporary, compression="zstd")
        temporary.replace(destination)
        rows += len(frame)
        if index == 1 or index % 16 == 0 or index == len(paths):
            print(json.dumps({"features": raw_root.name, "parts": index, "rows": rows}), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Use scratch space, e.g. /tmp/avito-neural-data")
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"), default=("train", "val", "test"))
    parser.add_argument("--prior-source-indices", nargs="+", type=int, default=PRIOR_SOURCE_INDICES)
    parser.add_argument("--expected-train-shards", type=int, default=512)
    parser.add_argument("--skip-priors", action="store_true")
    parser.add_argument("--skip-features", action="store_true")
    parser.add_argument("--train-features", action="store_true", help="Also precompute every train shard on CPU")
    parser.add_argument("--reference-priors", type=Path, help="Optional keyed numerical comparison to a released table")
    args = parser.parse_args()
    if args.skip_features and args.train_features:
        parser.error("--train-features and --skip-features are mutually exclusive")
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    report = {"state": "running", "archive": str(args.archive), "archive_bytes": args.archive.stat().st_size,
              "created_at": datetime.now(timezone.utc).isoformat(), "splits": {}, "files": [],
              "source_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                 for name in ("neural_prepare.py", "features.py", "item_priors.py")}}
    report_path = args.output / "preparation.json"
    split_paths = {}
    with ZipFile(args.archive) as archive:
        for split in dict.fromkeys(args.splits):
            prefix = f"competition/{split}/"
            parts = sorted(name for name in archive.namelist()
                           if name.startswith(prefix + "impressions/") and name.endswith(".parquet"))
            if not parts or (split == "train" and len(parts) != args.expected_train_shards):
                raise ValueError(f"Unexpected raw shard coverage for {split}: {len(parts)}")
            members = [prefix + "item_embeddings/data.meta", prefix + "item_embeddings/data.memmap", *parts]
            missing_bytes = sum(archive.getinfo(name).file_size for name in members
                                if not (args.output / split / name.removeprefix(prefix)).exists())
            if missing_bytes + (512 << 20) > shutil.disk_usage(args.output).free:
                raise OSError(f"Insufficient scratch space for {split}: needs {missing_bytes:,} bytes")
            for index, member in enumerate(members, 1):
                destination = args.output / split / member.removeprefix(prefix)
                record = extract_checked(archive, member, destination)
                record["path"] = str(destination.relative_to(args.output))
                report["files"].append(record)
                if index <= 2 or index % 32 == 0 or index == len(members):
                    print(json.dumps({"split": split, "extracted": index, "total": len(members),
                                      "elapsed_s": round(time.monotonic() - started, 1)}), flush=True)
                    write_json(report_path, report)
            paths = [args.output / split / "impressions" / Path(name).name for name in parts]
            split_paths[split] = paths
            report["splits"][split] = split_counts(paths)
            write_json(report_path, report)
        if "test" in split_paths:
            record = extract_checked(archive, "competition/sample_submission.parquet", args.output / "sample_submission.parquet")
            record["path"] = "sample_submission.parquet"
            report["files"].append(record)
    if "train" in split_paths and "val" in split_paths:
        if report["splits"]["train"]["timestamp_max"] >= report["splits"]["val"]["timestamp_min"]:
            raise ValueError("Production pretraining data must strictly precede randomized validation")
    if "train" in split_paths and not args.skip_priors:
        report["prior_map"] = build_priors(split_paths["train"], args.output, args.prior_source_indices)
        if args.reference_priors:
            expected = pl.read_parquet(args.reference_priors).sort("item_id")
            actual = pl.read_parquet(args.output / "priors/item_priors.parquet").sort("item_id")
            if expected.columns != actual.columns or not expected["item_id"].equals(actual["item_id"]):
                raise ValueError("Released and reconstructed prior keys/schema differ")
            for name in expected.columns[1:]:
                np.testing.assert_allclose(actual[name].to_numpy(), expected[name].to_numpy(), rtol=1e-6, atol=1e-7, equal_nan=True)
            report["reference_priors_match"] = True
    if not args.skip_features:
        for split in (("train", "val", "test") if args.train_features else ("val", "test")):
            if split in split_paths:
                rows = prepare_features(args.output / split, split_paths[split], args.output / "features" / split)
                if rows != report["splits"][split]["candidates"]:
                    raise AssertionError("Feature generation lost candidates")
                report["splits"][split]["feature_rows"] = rows
                report["splits"][split]["feature_bytes"] = sum(path.stat().st_size for path in
                                                                (args.output / "features" / split).glob("*.parquet"))
    report.update(state="completed", completed_at=datetime.now(timezone.utc).isoformat(),
                  elapsed_s=round(time.monotonic() - started, 2))
    write_json(report_path, report)
    print(json.dumps({"state": report["state"], "elapsed_s": report["elapsed_s"],
                      "splits": {key: {k: value[k] for k in ("feeds", "candidates")}
                                 for key, value in report["splits"].items()}}), flush=True)


if __name__ == "__main__":
    main()

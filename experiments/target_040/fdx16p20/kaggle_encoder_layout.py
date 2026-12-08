"""Bind the encoder targets and pre2_fe presence to the official candidate order."""
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from avito_ranker import paths
from avito_ranker.data.flatten import feed_offsets, rows_of_feeds
from avito_ranker.features.trajectory_encoder import corpus, score
from .storage import digest


def payload_sha(values):
    return hashlib.sha256(memoryview(np.ascontiguousarray(values)).cast("B")).hexdigest()


def roster(table, feeds):
    first = table["cand_off"].to_numpy().astype(np.int64, copy=False)
    sizes = table["M"].to_numpy().astype(np.int64, copy=False)
    row_sha = hashlib.sha256()
    for lo in range(0, len(feeds), 8192):
        selected = feeds[lo:lo+8192]
        rows = rows_of_feeds(first[selected], sizes[selected]).astype("<i8", copy=False)
        row_sha.update(memoryview(rows).cast("B"))
    return dict(feeds=len(feeds), rows=int(sizes[feeds].sum()),
                feed_indices_sha256=payload_sha(feeds.astype("<i8", copy=False)),
                candidate_rows_sha256=row_sha.hexdigest())


def verify_table(table, expected):
    if len(table) != expected["feeds"] or set(table.columns) != set(expected["feed_columns"]):
        raise ValueError("Different feed table schema or size")
    for key, entry in expected["feed_columns"].items():
        values = table[key].to_numpy()
        if values.dtype.str != entry["dtype"] or payload_sha(values) != entry["sha256"]:
            raise ValueError(f"Different values in feed table column {key}")
    sizes = table["M"].to_numpy()
    if (not np.array_equal(table["fidx"], np.arange(len(table))) or np.any(sizes <= 0)
            or not np.array_equal(table["cand_off"], feed_offsets(sizes.astype(np.int64)))):
        raise ValueError("Noncontiguous candidate or feed indices")


def build(flat, windows, expected, window_hashes, output):
    output.mkdir(parents=True, exist_ok=True)
    report = dict(sample_feeds=60_000, bitorder="little", column=["pre2_fe", "presence"],
                  splits={}, targets={}, files={})
    config = ["[data]", "flat = " + json.dumps(str((output/"flat").resolve())), "[encoder.corpus]"]
    for name, source in windows.items():
        if digest(source) != window_hashes[name]:
            raise ValueError(f"Different native window file for {name}")
        dest = output/name/"window_feeds.npy"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        report["files"][str(dest.relative_to(output))] = digest(dest)
        config.append(name + " = " + json.dumps(str(dest.parent.resolve())))
    with TemporaryDirectory() as tmp:
        file = Path(tmp)/"layout.toml"
        file.write_text("\n".join(config)+"\n")
        previous = os.environ.get("AVITO_PATHS")
        os.environ["AVITO_PATHS"] = str(file)
        paths._table.cache_clear()
        try:
            for split in ("train", "val", "test"):
                dest = output/"flat"/split/"feeds.parquet"
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(flat/split/"feeds.parquet", dest)
                table = pl.read_parquet(dest)
                verify_table(table, expected[split])
                report["files"][str(dest.relative_to(output))] = digest(dest)
                active = np.ones(len(table), dtype=bool)
                if split == "train":
                    active.fill(False)
                    timestamps = table["timestamp"].to_numpy()
                    for i in (1, 2, 3):
                        name = f"window{i}"
                        _, feeds = score.target_feeds(name, report["sample_feeds"])
                        begin, end = corpus.window_bounds(i)
                        by_date = np.flatnonzero((timestamps >= begin) & (timestamps < end))
                        if not np.array_equal(feeds, by_date) or active[feeds].any():
                            raise ValueError(f"Window dates, indices or disjointness differ for {name}")
                        active[feeds] = True
                        report["targets"][name] = roster(table, feeds)
                        _, sample = score.target_feeds(name+"_sample", report["sample_feeds"])
                        if len(sample) != min(len(feeds), report["sample_feeds"]) or not np.isin(sample, feeds).all():
                            raise ValueError(f"Invalid scale-alignment sample for {name}")
                        report["targets"][name+"_sample"] = roster(table, sample)
                else:
                    _, feeds = score.target_feeds(split, report["sample_feeds"])
                    report["targets"][split] = roster(table, feeds)
                sizes = table["M"].to_numpy().astype(np.int64, copy=False)
                packed = np.packbits(np.repeat(active, sizes), bitorder="little")
                presence = output/(split+"-presence.npy")
                np.save(presence, packed, allow_pickle=False)
                report["files"][presence.name] = digest(presence)
                entry = dict(feeds=len(table), rows=int(sizes.sum()), covered_feeds=int(active.sum()),
                             covered_rows=int(sizes[active].sum()), presence_sha256=report["files"][presence.name])
                report["splits"][split] = entry
                print(split, entry, flush=True)
        finally:
            if previous is None:
                del os.environ["AVITO_PATHS"]
            else:
                os.environ["AVITO_PATHS"] = previous
            paths._table.cache_clear()
    (output/"fdx-encoder-layout.json").write_text(json.dumps(report, indent=2)+"\n")
    return report


def main():
    inputs = Path("/kaggle/input")
    lineage = json.loads(os.environ["FDX_LAYOUT_PARENTS"])
    receipts = {}
    for name, sha in lineage.items():
        matches = list(inputs.rglob("fdx-"+name+".json"))
        if len(matches) != 1 or digest(matches[0]) != sha:
            raise ValueError(f"Different mounted {name} input")
        receipts[name] = matches[0]
    native = receipts.pop("trajectory-flat")
    windows = {name: file.parent/"window_feeds.npy" for name, file in receipts.items()}
    window_hashes = {name: json.loads(file.read_text())["files"]["window_feeds.npy"]["sha256"]
                     for name, file in receipts.items()}
    build(native.parent, windows, json.loads(native.read_text()), window_hashes, Path("/kaggle/working/encoder-layout"))


if __name__ == "__main__":
    main()

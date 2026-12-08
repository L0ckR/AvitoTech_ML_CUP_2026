"""Verify official raw members and extend the original seeded shard sample."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from zipfile import ZipFile
import zlib

import numpy as np

from experiments.target_039.position_permutation.refit import stage_inputs as old

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-expand120-20261120")
OLD = json.loads((old.WORK / "raw-inventory.json").read_text())
RAW_DIRS = [
    Path(x)
    for x in (
        "/tmp/avito-model-plan/raw_train",
        "/tmp/avito-fulltrain-duplicate-audit",
        "/tmp/avito-fulltrain-prior-check",
        "/tmp/avito-ml-cup-2026/neural-raw/train/impressions",
    )
]


def members(count):
    with ZipFile(old.ARCHIVE) as archive:
        parts = sorted(
            (
                i
                for i in archive.infolist()
                if i.filename.startswith("competition/train/impressions/")
                and i.filename.endswith(".parquet")
            ),
            key=lambda i: i.filename,
        )
    order = np.random.default_rng(666).permutation(len(parts))
    assert len(parts) == 512 and {Path(parts[i].filename).name for i in order[:64]} == set(OLD)
    return [parts[i] for i in order[:count]]


def stage_one(info):
    name = Path(info.filename).name
    dest = WORK / "raw" / name
    candidates = ([Path(OLD[name])] if name in OLD else []) + [d / name for d in RAW_DIRS] + [dest]
    for source in candidates:
        if source.is_file() and source.stat().st_size == info.file_size:
            if zlib.crc32(source.read_bytes()) != info.CRC:
                raise ValueError(f"Inconsistent cached official shard {source}")
            return name, str(source)
    content = old.fetch_member(info)
    partial = dest.with_suffix(".partial")
    partial.write_bytes(content)
    partial.replace(dest)
    return name, str(dest)


def main(count):
    (WORK / "raw").mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        raw = {}
        for k, (name, path) in enumerate(pool.map(stage_one, members(count)), 1):
            raw[name] = path
            if k % 16 == 0:
                print(f"Verified {k} of {count} raw members", flush=True)
    assert len(raw) == count
    path = WORK / "raw-inventory.json"
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(raw, indent=2) + "\n")
    tmp.replace(path)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--count", type=int, default=128)
    main(cli.parse_args().count)

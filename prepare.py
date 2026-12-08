"""Build reusable feature Parquets from the official Avito data archive."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import fsspec
import numpy as np

from features import candidate_features


SOURCE = "https://storage.yandexcloud.net/avitotech-mlcup-2026/competition.zip"


def extract(archive, member, destination):
    with archive.open(member) as source, destination.open("wb") as output:
        shutil.copyfileobj(source, output, length=16 << 20)


def prepare_split(archive, split, output, scratch, train_shards, seed):
    root = f"competition/{split}"
    parts = sorted(
        member for member in archive.namelist()
        if member.startswith(f"{root}/impressions/") and member.endswith(".parquet")
    )
    if split == "train" and train_shards:
        indices = np.random.default_rng(seed).permutation(len(parts))[:train_shards]
        parts = [parts[index] for index in sorted(indices)]
    if not parts:
        raise ValueError(f"No impression files for {split}")

    output.mkdir()
    embedding_member = f"{root}/item_embeddings/data.memmap"
    metadata = json.loads(archive.read(f"{root}/item_embeddings/data.meta"))
    required = archive.getinfo(embedding_member).file_size + max(
        archive.getinfo(member).file_size for member in parts
    )
    if shutil.disk_usage(scratch).free < required:
        raise OSError(f"{split} needs {required:,} scratch bytes")

    rows = 0
    with TemporaryDirectory(dir=scratch) as temporary:
        work = Path(temporary)
        embedding_path = work / "embeddings"
        print(f"{split} extracting embeddings, scratch requirement {required / 1e9:.2f} GB", flush=True)
        extract(archive, embedding_member, embedding_path)
        metadata["shape"] = tuple(metadata["shape"])
        embeddings = np.memmap(embedding_path, mode="r", **metadata)
        raw = work / "impressions.parquet"
        for index, member in enumerate(parts, 1):
            extract(archive, member, raw)
            features = candidate_features(raw, embeddings)
            features.write_parquet(output / Path(member).name, compression="zstd")
            rows += features.height
            if index == 1 or index % 16 == 0 or index == len(parts):
                print(f"{split} {index}/{len(parts)} shards, {rows:,} candidates", flush=True)
        del embeddings
    return {"rows": rows, "parts": [Path(part).name for part in parts]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=SOURCE, help="Official ZIP URL or local ZIP path")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, default=Path("/tmp"))
    parser.add_argument("--train-shards", type=int, default=64, help="Use 0 for every train shard")
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"), default=("train", "val", "test"))
    args = parser.parse_args()
    if args.train_shards < 0:
        parser.error("--train-shards must be nonnegative")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"source": args.source, "seed": args.seed, "splits": {}}
    with fsspec.open(args.source, "rb", block_size=16 << 20) as file, ZipFile(file) as archive:
        extract(archive, "competition/sample_submission.parquet", args.output / "sample_submission.parquet")
        for split in dict.fromkeys(args.splits):
            report["splits"][split] = prepare_split(
                archive, split, args.output / split, args.scratch, args.train_shards, args.seed
            )
    (args.output / "preparation.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

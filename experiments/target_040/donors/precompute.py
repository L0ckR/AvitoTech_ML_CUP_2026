"""Populate the same candidate-order feature cache ahead of GPU training."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

from .index import DEFAULT_CACHE, DonorIndex, REFERENCE, checksum
from .prepare import OfficialInputs


def query(frame, split, part):
    sizes = frame["item_id"].list.len().to_numpy()
    anchors = frame["history__item_id"].list.head(32)
    length = anchors.list.len().fill_null(0).to_numpy()
    padded = np.zeros((len(frame), 32), dtype="i4")
    padded[np.arange(32)[None, :] < length[:, None]] = anchors.filter(pl.Series(length > 0)).explode().to_numpy()
    return SimpleNamespace(split=split, part=part, uid=frame["user_id"].to_numpy(),
                           timestamp=frame["timestamp"].to_numpy(), hid=padded,
                           iid=frame["item_id"].explode().to_numpy(),
                           offset=np.r_[np.int32(0), sizes.cumsum(dtype="i4")])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--archive", type=Path)
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--workers", type=int, default=4)
    args=p.parse_args()
    donor = DonorIndex(args.cache)
    inputs = OfficialInputs(args.raw, args.archive, False)
    columns = ["user_id","timestamp","item_id","history__item_id"]
    for split in ["val", "train", "test"]:
        if args.archive and split == "train" and not (args.raw / split / "impressions").is_dir():
            # Index all local ZIP headers once before sharing the read-only offsets with workers.
            if inputs.local_member(inputs.files[split][-1]) is None:
                raise ValueError("Train impression members still incomplete")
        def one(spec):
            part, member = spec
            frame = inputs.read(member, columns)
            values = donor.for_shard(query(frame, split, part))
            return len(values), checksum(Path(values.filename))
        with ThreadPoolExecutor(args.workers) as pool:
            hashes=[]
            rows=0
            for i, (count, digest) in enumerate(pool.map(one, enumerate(inputs.files[split])), 1):
                hashes.append(digest)
                rows+=count
                if i % 32 == 0:
                    print(split,i,rows,flush=True)
        def aggregate(parts):
            return hashlib.sha256("".join(f"{i:03d} {hashes[i]}\n" for i in parts).encode("ascii")).hexdigest()
        out={"shards":len(hashes),"rows":rows,"sha256_of_ordered_per_shard_hashes":aggregate(range(len(hashes)))}
        if split in REFERENCE["primary"]:
            parts = sorted(np.random.default_rng(51762).permutation(512)[:64]) if split=="train" else range(64)
            expected = REFERENCE["primary"][split]["sha256_of_ordered_per_shard_hashes"]
            if aggregate(parts) != expected:
                raise ValueError(f"{split} feature hashes differ from the previously issued graph")
            out["reference_subset_sha256"] = expected
        (args.cache/f"{split}-features.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__ == "__main__":
    main()

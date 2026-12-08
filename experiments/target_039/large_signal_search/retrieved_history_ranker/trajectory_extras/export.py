"""Export three frozen preferences for every official val/test key, one native shard at a time."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import polars as pl
import torch

from .adapter import BOOK_SHA, CHECKPOINT_SHA, NAMES, TrajectoryEncoder, check_coordinates
from .. import evaluate as ev
from .. import seed_pool, train

WORK = train.WORK/"trajectory-extras"/"organic-ordered-v1"
FIELDS = NAMES[-3:]


def native_keys(shard):
    return pl.DataFrame(dict(feed_id=np.repeat(shard.feed,shard.size), item_id=shard.iid))


def read_matrix(shard):
    """Read [native_candidate_row, 3] FP32 features, preserving the ranker's candidate order."""
    check_coordinates(shard)
    path = WORK/shard.split/f"{int(shard.part):03d}.parquet"
    frame = pl.read_parquet(path)
    if frame.columns!=[*ev.KEY,*FIELDS] or not frame.select(ev.KEY).equals(native_keys(shard)):
        raise ValueError(f"Trajectory feature keys differ from {shard.split}-{shard.part}")
    x = frame.select(FIELDS).to_numpy()
    if x.dtype!=np.float32 or not np.isfinite(x).all():
        raise ValueError("Invalid trajectory matrix")
    return x


def stage(split, enc):
    folder = WORK/split
    folder.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    outputs, total, coverage = [],0,0
    identity = hashlib.sha256()
    for k in train.parts(split):
        shard=train.Shard(split,k)
        dest=folder/f"{k:03d}.parquet"
        if not dest.exists():
            x=enc.scores(shard)
            frame=native_keys(shard).hstack(pl.DataFrame(x,schema=list(FIELDS)))
            with NamedTemporaryFile(dir=folder,suffix=".parquet",delete=False) as temp:
                tmp=Path(temp.name)
            try:
                frame.write_parquet(tmp)
                os.replace(tmp,dest)
            finally:
                tmp.unlink(missing_ok=True)
        read=read_matrix(shard)
        total+=len(read)
        coverage+=int(read[:,-1].sum())
        identity.update(f"{k:03d} {ev.sha(dest)}\n".encode("ascii"))
        outputs.append(dest)
        if (k+1)%16==0:
            print(split, len(outputs), "shards",total,"rows", flush=True)
    keys,_=seed_pool.canonical(split)
    actual=pl.scan_parquet(outputs).select(ev.KEY).sort(ev.KEY).collect()
    if not actual.cast(keys.schema).equals(keys):
        raise ValueError(f"Exported {split} rows differ from all official candidate keys")
    return dict(split=split, shards=len(outputs), feeds=keys["feed_id"].n_unique(), candidate_keys=total,
                known_preference=coverage, absent=total-coverage, path=str(folder), fields=FIELDS,
                frozen_checkpoint_sha256=CHECKPOINT_SHA, train_book_sha256=BOOK_SHA,
                aggregate_file_sha256=identity.hexdigest(), seconds=time.monotonic()-start,
                all_official_keys_match=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split",choices=("val","test"),nargs="+")
    args=cli.parse_args()
    torch.set_num_threads(1)
    enc=TrajectoryEncoder("cpu")
    for split in args.split:
        record=stage(split,enc)
        ev.write_report(Path(__file__).with_name(f"export-{split}.json"),record)
        print(json.dumps(record),flush=True)

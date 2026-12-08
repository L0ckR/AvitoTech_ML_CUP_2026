"""Fill the upstream chronological flat layout one raw shard at a time."""
import argparse
import fcntl
import hashlib
from pathlib import Path

import numpy as np
import polars as pl
from avito_ranker.data import flatten as fmt
from avito_ranker.paths import path

def scatter(split, folder, *, files=None, read_shard=None, keep=None):
    if files is None:
        files = sorted((path("data.competition")/split/"impressions").glob("part-*.parquet"))
    if len(files)!=(512 if split=="train" else 64):
        raise ValueError(f"Missing {split} shards")
    feed_columns = (
        "feed_id","timestamp","user_id",pl.col("item_id").list.len().cast(pl.Int32).alias("M"),
        pl.col("history__item_id").list.len().fill_null(0).cast(pl.Int32).alias("H")
    )
    if read_shard is None:
        meta = pl.scan_parquet(files).select(*feed_columns).sort("timestamp","feed_id").collect()
        read_shard = pl.read_parquet
    else:
        fields = ["feed_id","timestamp","user_id","item_id","history__item_id"]
        summaries = [read_shard(file, columns=fields).select(*feed_columns) for file in files]
        meta = pl.concat(summaries).sort("timestamp","feed_id")
        del summaries
    if meta["feed_id"].n_unique()!=meta.height:
        raise ValueError("Repeated feeds in input")
    feeds = meta.with_columns(pl.int_range(pl.len(), dtype=pl.Int32).alias("fidx"),
                              pl.Series("cand_off",fmt.feed_offsets(meta["M"].to_numpy().astype("i8"))),
                              pl.Series("hist_off",fmt.feed_offsets(meta["H"].to_numpy().astype("i8"))))
    feeds = feeds.select("fidx","feed_id","timestamp","user_id","M","H","cand_off","hist_off")
    feeds.write_parquet(folder/"feeds.parquet")
    counts = {k:int(feeds[k].sum()) for k in ("M","H")}
    cand_offsets,hist_offsets = [feeds[k].to_numpy() for k in ("cand_off","hist_off")]
    arrays = {}
    seen = np.zeros(len(feeds),bool)
    def put(name, length, rows, values):
        if keep is not None and name not in keep:
            return
        if name not in arrays:
            arrays[name] = np.lib.format.open_memmap(folder/f"{name}.npy",dtype=values.dtype,mode="w+",
                                                    shape=(length,*values.shape[1:]))
        dest = arrays[name]
        if values.dtype!=dest.dtype or len(rows)!=len(values):
            raise ValueError(f"Misaligned {name} in {split}")
        dest[rows] = values

    reference = feeds.select("feed_id","fidx").sort("feed_id")
    lookup, order = reference["feed_id"].to_numpy(), reference["fidx"].to_numpy()
    for i,file in enumerate(files,1):
        frame = read_shard(file)
        raw_ids = frame["feed_id"].to_numpy()
        where = np.searchsorted(lookup,raw_ids)
        if not np.array_equal(lookup[where],raw_ids):
            raise ValueError("Unexpected feed key")
        indices = order[where]
        if seen[indices].any():
            raise ValueError("Feed appeared twice")
        seen[indices] = True
        m = frame["item_id"].list.len().to_numpy().astype("i8")
        h = frame["history__item_id"].list.len().fill_null(0).to_numpy().astype("i8")
        cr = fmt.rows_of_feeds(cand_offsets[indices],m)
        hr = fmt.rows_of_feeds(hist_offsets[indices],h)
        put("user_emb",len(feeds),indices,frame["user_embedding"].list.to_array(128).to_numpy())
        put("cand_fidx",counts["M"],cr,np.repeat(indices,m))
        put("hist_fidx",counts["H"],hr,np.repeat(indices,h))
        put("hist_hpos",counts["H"],hr,(np.arange(len(hr))-np.repeat(fmt.feed_offsets(h),h)).astype("i2"))
        for col in (*fmt.CANDIDATE_COLUMNS, *fmt.OPTIONAL_CANDIDATE_COLUMNS):
            if col in frame:
                put("cand_"+fmt._candidate_name(col),counts["M"],cr,frame[col].explode().to_numpy())
        for col in fmt.HISTORY_COLUMNS:
            values = frame[col].filter(pl.Series(h>0)).explode().to_numpy()
            put("hist_"+fmt._history_name(col),counts["H"],hr,values)
        if i%128==0:
            print(split, i, "shards",flush=True)
    if not seen.all():
        raise ValueError("Missing input feeds")
    for a in arrays.values():
        a.flush()
    return dict(feeds=len(feeds), candidates=counts["M"], history_events=counts["H"],
                arrays={k:dict(dtype=str(v.dtype),shape=list(v.shape)) for k,v in arrays.items()})


def check_reference(proposed, other):
    files = sorted(proposed.glob("*.npy"))
    if [p.name for p in files] != sorted(p.name for p in other.glob("*.npy")):
        raise ValueError("Flat field set differs")
    if not pl.read_parquet(proposed/"feeds.parquet").equals(pl.read_parquet(other/"feeds.parquet")):
        raise ValueError("Feed chronology differs")
    for file in files:
        a,b=[np.load(p,mmap_mode="r") for p in (file,other/file.name)]
        if a.dtype!=b.dtype or not np.array_equal(a,b,equal_nan=True):
            raise ValueError(f"Upstream flatten mismatch for {file}")


def main(split):
    from neural_prepare import write_json
    root = path("data.flat")
    root.mkdir(parents=True,exist_ok=True)
    dest = root/split
    with (root/(split+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (dest/"complete.json").exists():
            return
        stage = root/(split+".staging")
        stage.mkdir(exist_ok=True)
        record = scatter(split, stage)
        if split in ("val","test"):
            ref = root/"upstream-check"
            fmt.flatten_split(split, out_dir=ref,competition_dir=path("data.competition"))
            check_reference(stage, ref/split)
            record["all_values_equal_upstream"] = True
        source = Path(fmt.__file__)
        record["upstream_flatten_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
        write_json(stage/"complete.json",record)
        stage.rename(dest)
        print(split,record["feeds"],record["candidates"],record["history_events"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split",nargs="+",choices=("val","test","train"))
    for name in p.parse_args().split:
        main(name)

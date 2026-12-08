"""Compare every stored train value to the released flattening code on its source Parquet shard."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import polars as pl
from avito_ranker.data import flatten
from avito_ranker.paths import path


def verify(split):
    raw = path("data.competition")/split/"impressions"
    flat = path("data.flat")/split
    feeds = pl.read_parquet(flat/"feeds.parquet")
    fields = ("feed_id","timestamp","user_id","M","H")
    np.testing.assert_array_equal(feeds["fidx"].to_numpy(),np.arange(len(feeds)))
    assert feeds.select("timestamp","feed_id").equals(feeds.sort("timestamp","feed_id").select("timestamp","feed_id"))
    for size,offset in (("M","cand_off"),("H","hist_off")):
        np.testing.assert_array_equal(flatten.feed_offsets(feeds[size].to_numpy()),feeds[offset].to_numpy())
    lookup = feeds.sort("feed_id")
    ids,indices = [lookup[k].to_numpy() for k in ("feed_id","fidx")]
    seen = np.zeros(len(feeds),bool)
    arrays = {p.stem:np.load(p,mmap_mode="r") for p in flat.glob("*.npy")}
    files = sorted(raw.glob("part-*.parquet"))
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        shard = directory/split/"impressions"/"part.parquet"
        shard.parent.mkdir(parents=True)
        for i,file in enumerate(files,1):
            shard.symlink_to(file.resolve())
            rows = {}
            checked = set()
            def table_sink(_,part,__):
                fid = part["feed_id"].to_numpy()
                ix = np.searchsorted(ids,fid)
                np.testing.assert_array_equal(fid,ids[ix])
                ix = indices[ix]
                matched = feeds[ix]
                if seen[ix].any() or not part.select(fields).equals(matched.select(fields)):
                    raise ValueError("Missing, duplicated or displaced feed")
                seen[ix] = True
                rows["user"] = ix
                for key,offset,size in (("cand","cand_off","M"),("hist","hist_off","H")):
                    rows[key] = flatten.rows_of_feeds(matched[offset].to_numpy(),matched[size].to_numpy())
            def array_sink(file,values,_):
                key = file.stem
                prefix = key.split("_",1)[0]
                expected = rows["user"][values] if key in ("cand_fidx","hist_fidx") else values
                checked.add(key)
                a = arrays[key][rows[prefix]]
                if a.dtype!=expected.dtype or not np.array_equal(a,expected,equal_nan=True):
                    raise ValueError(f"{split} shard {i}: upstream mismatch in {key}")
            with patch.object(flatten,"save_array",array_sink),patch.object(flatten,"save_frame",table_sink):
                flatten.flatten_split(split,out_dir=directory/"sink",competition_dir=directory)
            shard.unlink()
            if checked!=set(arrays):
                raise ValueError("The upstream and local flat field sets differ")
            if i%64==0:
                print(split,i,len(files),flush=True)
    if not seen.all():
        raise ValueError("Incomplete flat roster")
    return dict(shards=len(files),feeds=len(feeds),candidates=int(feeds["M"].sum()),events=int(feeds["H"].sum()),
                fields=sorted(arrays),upstream_sha=hashlib.sha256(Path(flatten.__file__).read_bytes()).hexdigest())


if __name__=="__main__":
    result = {s:verify(s) for s in ("val","test","train")}
    Path(__file__).with_name("flat-parity.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)

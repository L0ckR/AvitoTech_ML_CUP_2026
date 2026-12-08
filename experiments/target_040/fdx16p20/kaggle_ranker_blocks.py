"""Pack the complete native ranker views for one contiguous part of the official candidate table."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import polars as pl
from avito_ranker import paths
from avito_ranker.features.names import ENCODER_INPUTS

from .kaggle_encoder_features import WINDOWS, checked_layout
from .ranker_pack import columns, input_blocks, key, read_presence
from .storage import digest


PARTS = ("early", *WINDOWS, "val", "test")


def train_intervals(layout_file, layout):
    folder = layout_file.parent
    table = pl.read_parquet(folder/"flat/train/feeds.parquet",columns=["cand_off","M"])
    offsets = np.r_[table["cand_off"].to_numpy(),layout["splits"]["train"]["rows"]]
    if not np.array_equal(np.diff(offsets),table["M"].to_numpy()):
        raise ValueError("Invalid native train offsets")
    ranges = {}
    for window in WINDOWS:
        feed = np.load(folder/window/"window_feeds.npy",allow_pickle=False)
        if not len(feed) or not np.all(np.diff(feed)==1):
            raise ValueError(f"Noncontiguous chronological feeds for {window}")
        first,end = int(feed[0]),int(feed[-1])+1
        lo,hi = int(offsets[first]),int(offsets[end])
        expected = layout["targets"][window]
        if len(feed)!=expected["feeds"] or hi-lo!=expected["rows"]:
            raise ValueError(f"Different candidate interval for {window}")
        ranges[window] = (first,end,lo,hi)
    first_end,_,early_stop,_ = ranges[WINDOWS[0]]
    ranges["early"] = (0,first_end,0,early_stop)
    parts = [ranges[name] for name in ("early",*WINDOWS)]
    if (any(a[1]!=b[0] or a[3]!=b[2] for a,b in zip(parts,parts[1:])) or
            parts[-1][1]!=len(table) or parts[-1][3]!=int(offsets[-1]) or
            early_stop!=int(offsets[-1])-layout["splits"]["train"]["covered_rows"]):
        raise ValueError("The native windows do not partition all train candidates")
    return ranges


def locate(part,layout_file,layout):
    if part in ("val","test"):
        data=layout["splits"][part]
        return part,(0,data["feeds"],0,data["rows"])
    return "train",train_intervals(layout_file,layout)[part]


def encoder_arrays(part,receipt,layout_file,rows):
    if part=="early":
        if receipt is not None:
            raise ValueError("The early train interval has no encoder rows")
        return {}
    record=json.loads(receipt.read_text())
    if (record["target"]!=part or record["rows"]!=rows or record["layout_sha256"]!=digest(layout_file)
            or not set(ENCODER_INPUTS).issubset(record["files"])):
        raise ValueError(f"Different completed encoder features for {part}")
    buffers={}
    for name in ENCODER_INPUTS:
        file=receipt.parent/(name+".npy")
        array=np.load(file,mmap_mode="r",allow_pickle=False)
        if array.dtype!=np.float32 or array.shape!=(rows,) or digest(file)!=record["files"][name]:
            raise ValueError(f"Incorrect learned column {part}/{name}")
        buffers[name]=array
    return buffers


def write_block(part,layout_file,static,rounding,encoder,output):
    layout=checked_layout(layout_file)
    split,(first,end,lo,hi)=locate(part,layout_file,layout)
    size=hi-lo
    _,presence=read_presence(split,(layout_file,layout_file.parent/(split+"-presence.npy")))
    cols=columns()
    static_cols=[c for c in cols if c.file not in ENCODER_INPUTS]
    static_pos=[i for i,c in enumerate(cols) if c.file not in ENCODER_INPUTS]
    dynamic=[(i,c) for i,c in enumerate(cols) if c.file in ENCODER_INPUTS]
    raw=encoder_arrays(part,encoder,layout_file,size)
    missing=np.array([np.nan],np.float32)
    if any(c.scale(missing)[0]!=0 for _,c in dynamic):
        raise ValueError("The upstream handling of missing encoder values changed")
    output.mkdir(parents=True,exist_ok=True)
    with patch.dict(os.environ,{"AVITO_RANKER_STATIC":str(static.parent),"AVITO_RANKER_ROUNDING":str(rounding.parent)}):
        n,read=input_blocks(split,static_cols)
        if n!=layout["splits"][split]["rows"]:
            raise ValueError("Different static and encoder candidate counts")
        file=output/(part+".npy")
        matrix=np.lib.format.open_memmap(file,mode="w+",dtype=np.float16,shape=(size,len(cols)))
        payload=hashlib.sha256()
        for pos in range(0,size,262144):
            stop=min(pos+262144,size)
            span=slice(lo+pos,lo+stop)
            if not np.all(presence(span)==int(part!="early")):
                raise ValueError(f"Incorrect native encoder coverage at {part}/{pos}")
            block=np.empty((stop-pos,len(cols)),np.float16)
            block[:,static_pos]=read(span)
            for i,c in dynamic:
                if part=="early":
                    block[:,i]=0
                else:
                    values=raw[c.file][pos:stop]
                    if not np.isfinite(values).all():
                        raise ValueError(f"Missing learned score at {part}/{c.file}/{pos}")
                    block[:,i]=c.scale(values)
            matrix[pos:stop]=block
            payload.update(memoryview(block).cast("B"))
        matrix.flush()
        sample=np.unique(np.r_[0,size-1,np.random.default_rng(950).integers(size,size=8192)])
        probe=output/(part+"-probe.npz")
        np.savez_compressed(probe,rows=lo+sample,values=matrix[sample])
        del matrix
    parents={f.name:digest(f) for f in (layout_file,static,rounding)}
    if encoder is not None:
        parents[encoder.name]=digest(encoder)
    result=dict(part=part,split=split,first_feed=first,end_feed=end,first_row=lo,end_row=hi,
                columns=[list(key(c)) for c in cols],parents=parents,bytes=file.stat().st_size,
                sha256=digest(file),payload_sha256=payload.hexdigest(),probe_sha256=digest(probe))
    (output/("fdx-ranker-block-"+part+".json")).write_text(json.dumps(result,indent=2)+"\n")
    print(f"Packed {size:,} actual {part} rows with all {len(cols)} ranker inputs",flush=True)
    return result


def main():
    part=os.environ["FDX_RANKER_PART"]
    mount=Path("/kaggle/input")
    parents={}
    for name,expected in json.loads(os.environ["FDX_BLOCK_PARENTS"]).items():
        matches=list(mount.rglob(name))
        if len(matches)!=1 or digest(matches[0])!=expected:
            raise ValueError(f"Different mounted parent {name}")
        parents[name]=matches[0]
    with TemporaryDirectory() as temp:
        config=Path(temp)/"paths.toml"
        config.write_text("[configs]\nrecipes = "+json.dumps(str(Path(os.environ["FDX_SOURCE"])/"configs/recipes"))+"\n")
        with patch.dict(os.environ,{"AVITO_PATHS":str(config)}):
            paths._table.cache_clear()
            write_block(part,parents["fdx-encoder-layout.json"],parents["fdx-static-ranker.json"],
                        parents["fdx-static-rounding.json"],parents.get("fdx-features-"+part+".json"),
                        Path("/kaggle/working/ranker-block"))


if __name__=="__main__":
    main()

"""Build the chronological flat inputs for all ten trajectory encoders and their scoring on Kaggle."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
from zipfile import ZipFile

import numpy as np
import polars as pl

from experiments.target_040.reference_inputs.flatten import scatter
from .storage import digest, read_payload


FIELDS = ("cand_item_id","cand_category_id","cand_emb_idx","hist_item_id","hist_emb_idx","hist_event_type",
          "hist_event_source","hist_category_id")
SPLITS = ("train","val","test")


def ranker_fields(split):
    return ("user_emb","cand_fidx",*(f"cand_f{i}" for i in range(1,6)),
            *(("cand_target",) if split!="test" else ()),*(("cand_pos",) if split=="train" else ()))


def embedding_files(folder):
    return {n:dict(bytes=(folder/n).stat().st_size,sha256=digest(folder/n)) for n in ("data.meta","data.memmap")}


def signature(folder,fields=FIELDS):
    feeds = pl.read_parquet(folder/"feeds.parquet")
    table = {}
    for name in feeds.columns:
        values = np.ascontiguousarray(feeds[name].to_numpy())
        table[name] = dict(dtype=values.dtype.str, sha256=hashlib.sha256(values.tobytes()).hexdigest())
    arrays = {}
    for name in fields:
        file = folder/(name+".npy")
        arr = np.load(file,mmap_mode="r")
        with read_payload(file,arr.offset) as (stream,_):
            sha = hashlib.file_digest(stream,"sha256").hexdigest()
        arrays[name] = dict(dtype=arr.dtype.str,shape=list(arr.shape),sha256=sha)
    return dict(feeds=len(feeds),feed_columns=table,arrays=arrays)


def main():
    inputs = Path("/kaggle/input")
    archives = list(inputs.rglob("competition.zip"))
    if len(archives)!=1 or archives[0].stat().st_size!=19_246_962_474:
        raise ValueError("The official archive is required")
    source = Path(os.environ["FDX_SOURCE"])
    ranker = os.environ.get("FDX_INPUT_KIND")=="ranker"
    kind = "ranker-inputs" if ranker else "trajectory-flat"
    expected = json.loads((source/(kind+"-signatures.json")).read_text())
    root = Path("/kaggle/working")/kind
    root.mkdir()
    config = source/"flat-paths.toml"
    config.write_text('[data]\nflat = "."\n')
    os.environ["AVITO_PATHS"] = str(config)
    print(f"Building {kind} on Kaggle CPU, {shutil.disk_usage(root).free:,} bytes free",flush=True)
    with ZipFile(archives[0]) as archive:
        def read_shard(name, columns=None):
            return pl.read_parquet(io.BytesIO(archive.read(name)),columns=columns)
        for split in SPLITS:
            dest = root/"flat"/split if ranker else root/split
            dest.mkdir(parents=True)
            prefix = f"competition/{split}/impressions/part-"
            shards = sorted(name for name in archive.namelist() if name.startswith(prefix) and name.endswith(".parquet"))
            fields = ranker_fields(split) if ranker else FIELDS
            scatter(split,dest,files=shards,read_shard=read_shard,keep=fields)
            actual = signature(dest,fields)
            if ranker:
                emb = root/"competition"/split/"item_embeddings"
                emb.mkdir(parents=True)
                for name in ("data.meta","data.memmap"):
                    with archive.open(f"competition/{split}/item_embeddings/{name}") as inp, (emb/name).open("xb") as out:
                        shutil.copyfileobj(inp,out,length=8<<20)
                actual["embeddings"] = embedding_files(emb)
            if actual != expected[split]:
                raise ValueError(f"Cloud and original flat values differ for {split}")
            print(f"Verified every column for {actual['feeds']:,} {split} feeds",flush=True)
    (root/("fdx-"+kind+".json")).write_text(json.dumps(expected,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--ranker-competition",type=Path,help="Include the ranker columns and this official competition's embeddings")
    args = parser.parse_args()
    if args.reference:
        if not args.output:
            parser.error("--reference requires --output")
        result = {}
        for split in SPLITS:
            result[split] = signature(args.reference/split,ranker_fields(split) if args.ranker_competition else FIELDS)
            if args.ranker_competition:
                result[split]["embeddings"] = embedding_files(args.ranker_competition/split/"item_embeddings")
            print(split,result[split]["feeds"],flush=True)
        args.output.write_text(json.dumps(result,indent=2)+"\n")
    else:
        main()

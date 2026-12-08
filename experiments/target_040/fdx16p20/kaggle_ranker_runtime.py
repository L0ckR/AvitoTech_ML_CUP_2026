"""Bind the two published flat inputs, exploration probabilities and ranker matrices for a hosted run."""
import json
import os
from pathlib import Path
import shutil

import numpy as np
import polars as pl
from avito_ranker import paths
from .kaggle_encoder_layout import verify_table
from .storage import digest


def mounted(mount,expected):
    result={}
    for name,sha in expected.items():
        hits=[file for file in mount.rglob(name) if digest(file)==sha]
        if len(hits)!=1:
            raise ValueError(f"Missing or different pinned ranker input {name}")
        result[name]=hits[0]
    return result


def bind(source,dest,copy=False):
    source=source.resolve(strict=True)
    dest.parent.mkdir(parents=True,exist_ok=True)
    if copy:
        shutil.copyfile(source,dest)
    else:
        dest.symlink_to(source)


def configure(source,parents,scratch,split_names,*,copy=False):
    trajectory=parents["fdx-trajectory-flat.json"]
    ranker=parents["fdx-ranker-inputs.json"]
    exploration=parents["exploration-complete.json"]
    traj_spec=json.loads(trajectory.read_text())
    rank_spec=json.loads(ranker.read_text())
    proba=exploration.with_name("train_prandom.npz")
    if digest(proba)!=json.loads(exploration.read_text())["sha256"]:
        raise ValueError("The exploration probability changed")
    for split in split_names:
        left,right=traj_spec[split],rank_spec[split]
        if (left["feeds"]!=right["feeds"] or left["feed_columns"]!=right["feed_columns"]
                or set(left["arrays"]).intersection(right["arrays"])):
            raise ValueError(f"The two mounted tables do not complement each other on {split}")
        base=ranker.parent/"flat"/split
        feed=base/"feeds.parquet"
        verify_table(pl.read_parquet(feed),right)
        dest=scratch/"flat"/split
        bind(feed,dest/feed.name)
        for original, spec in ((trajectory.parent/split,left),(base,right)):
            for name,info in spec["arrays"].items():
                file=original/(name+".npy")
                data=np.load(file,mmap_mode="r",allow_pickle=False)
                if (data.shape!=tuple(info["shape"]) or data.dtype.str!=info["dtype"]
                        or file.stat().st_size!=data.offset+data.nbytes):
                    raise ValueError(f"Different mounted {split}/{name}")
                bind(file,dest/file.name,copy=copy)
        for name,info in right["embeddings"].items():
            file=ranker.parent/"competition"/split/"item_embeddings"/name
            if file.stat().st_size!=info["bytes"] or digest(file)!=info["sha256"]:
                raise ValueError(f"Different item embedding table for {split}")
            bind(file,scratch/"competition"/split/"item_embeddings"/name,copy=copy)
    config=scratch/"ranker-paths.toml"
    config.write_text("[configs]\nrecipes = "+json.dumps(str(source/"configs/recipes"))
        +"\n[data]\nflat = \"flat\"\ncompetition = \"competition\"\n[exploration]\nprobability = "
        +json.dumps(str(proba))+"\n")
    os.environ["AVITO_PATHS"]=str(config)
    paths._table.cache_clear()


def block_entries(parents,split,*,prefix_only=False):
    parts=(("early",) if prefix_only else ("early","window1","window2","window3")) if split=="train" else (split,)
    entries=[]
    for part in parts:
        marker=parents["fdx-ranker-block-"+part+".json"]
        entries.append(dict(manifest=str(marker),sha256=digest(marker),matrix=str(marker.with_name(part+".npy"))))
    return entries


def bind_training_inputs(source,parents,scratch,splits):
    copy=shutil.disk_usage(scratch).free>(180<<30)
    configure(source,parents,scratch,splits,copy=copy)
    mappings={}
    for split in splits:
        entries=block_entries(parents,split)
        if copy:
            for entry in entries:
                original=Path(entry["matrix"])
                staged=scratch/"matrices"/original.name
                staged.parent.mkdir(exist_ok=True)
                shutil.copyfile(original,staged)
                entry["matrix"]=str(staged)
        mappings[split]=entries
    bound=scratch/"blocks.json"
    bound.write_text(json.dumps(mappings))
    os.environ["AVITO_RANKER_BLOCKS"]=str(bound)
    return mappings


def valid_scores(file,n):
    scores=np.load(file,mmap_mode="r",allow_pickle=False)
    if scores.shape!=(n,) or scores.dtype!=np.float32 or any(
            not np.isfinite(scores[i:i+1_000_000]).all() for i in range(0,n,1_000_000)):
        raise ValueError(f"Invalid terminal predictions at {file}")
    return scores

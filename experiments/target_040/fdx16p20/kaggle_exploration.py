"""Finish the released exploration-probability feature from the official archive on Kaggle CPU."""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import lightgbm as lgb
import numpy as np
import polars as pl

from avito_ranker.features import exploration
from experiments.target_040.reference_inputs.flatten import scatter


def one_input(inputs, name):
    files = list(inputs.rglob(name))
    if len(files) != 1:
        raise ValueError(f"Expected one mounted {name}, found {len(files)}")
    return files[0]


def main():
    inputs = Path("/kaggle/input")
    output = Path("/kaggle/working")
    archive_file = one_input(inputs, "competition.zip")
    booster_file = one_input(inputs, "04b_posproxy.txt")
    proxy_sha = hashlib.sha256(booster_file.read_bytes()).hexdigest()
    if proxy_sha != "cbd7bb8f7cf0ef65de399ba6e3089141259dba0225a92a685b23fd0fcc4a5785":
        raise ValueError("The mounted position proxy differs from the fitted model")
    if archive_file.stat().st_size != 19_246_962_474:
        raise ValueError("The competition archive is incomplete")
    temp = max((p for p in (Path("/kaggle/temp"), Path("/tmp")) if p.is_dir()),
               key=lambda p: shutil.disk_usage(p).free)
    print(f"Building exploration inputs on Kaggle CPU, scratch {temp}, free {shutil.disk_usage(temp).free:,}", flush=True)
    with TemporaryDirectory(dir=temp) as work:
        root = Path(work)
        config = root / "paths.toml"
        config.write_text('[data]\nflat = "flat"\ncompetition = "competition"\n')
        os.environ["AVITO_PATHS"] = str(config)
        flat = root / "flat" / "train"
        flat.mkdir(parents=True)
        with ZipFile(archive_file) as archive:
            prefix = "competition/train/"
            emb = root / prefix / "item_embeddings"
            emb.mkdir(parents=True)
            for name in ("data.meta", "data.memmap"):
                with archive.open(prefix + "item_embeddings/" + name) as source, (emb / name).open("xb") as dest:
                    shutil.copyfileobj(source, dest, length=8 << 20)
            shards = sorted(n for n in archive.namelist() if n.startswith(prefix + "impressions/part-") and n.endswith(".parquet"))
            def read_shard(name, columns=None):
                return pl.read_parquet(io.BytesIO(archive.read(name)), columns=columns)
            columns = {"user_emb","hist_category_id","hist_event_type","hist_emb_idx","cand_pos","cand_category_id",
                       "cand_emb_idx","cand_item_id",*(f"cand_f{i}" for i in range(1,6))}
            record = scatter("train", flat, files=shards, read_shard=read_shard, keep=columns)
            if (record["feeds"], record["candidates"], record["history_events"]) != (3151208,246745836,583586378):
                raise ValueError("The archive produced a different train population")
        print(f"Flat train verified for {record['feeds']:,} feeds", flush=True)
        # Scoring chunks are independent. Smaller chunks bound temporary Polars frames and join memory.
        exploration.SCORING_CHUNK_FEEDS = min(exploration.SCORING_CHUNK_FEEDS, 8192)
        proxy = lgb.Booster(model_file=str(booster_file))
        arrays = exploration.exploration_probability(proxy, threads=4, log=lambda s: print(s, flush=True))
        prob = arrays["p_random"]
        fitted = exploration.proxy_feed_sample()[:exploration.ENCODING_FEEDS + exploration.TREE_FEEDS]
        finite = np.isfinite(prob)
        if (not np.array_equal(arrays["fidx"], np.arange(record["feeds"])) or not np.isnan(prob[fitted]).all()
                or not finite.any() or np.isinf(prob).any() or not ((prob[finite] >= 0) & (prob[finite] <= 1)).all()):
            raise ValueError("Invalid fitted exploration probabilities")
        dest = output / "train_prandom.npz"
        exploration.save_exploration_probability(dest, arrays)
        with dest.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        receipt = dict(feeds=len(prob), estimated_feeds=int(finite.sum()), proxy_sha256=proxy_sha, sha256=sha)
        (output / "exploration-complete.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(receipt, flush=True)


if __name__ == "__main__":
    main()

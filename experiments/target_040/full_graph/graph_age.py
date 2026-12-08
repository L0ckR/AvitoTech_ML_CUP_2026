"""Match graph freshness to unlabeled test coverage before measuring NDCG with a delayed donor index."""
import argparse
from copy import copy
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from avito_ranker.data import flatten

from neural_prepare import write_json
from .. import validation
from ..donors import DonorIndex
from ..donors.precompute import query
from ..swing.measure import ndcg, offsets
from . import pool, train


HERE = Path(__file__).resolve().parent
LAGS = (0, 2, 4, 6, 8)
MEASURES = ("seen_in_histories", "seen_in_impressions", "has_common_buyer")
COLUMNS = ["user_id", "timestamp", "item_id", "history__item_id"]


def before(shard, cutoff):
    older = copy(shard)
    older.timestamp = np.minimum(shard.timestamp, cutoff).astype("i4")
    return older


def match(args):
    donors = DonorIndex(args.donors)
    origin, width = (donors.receipt[k] for k in ("origin", "width_seconds"))
    last = int(flatten.read_feeds("train")["timestamp"].max())
    end = origin + ((last - origin) // width + 1) * width
    cutoffs = {d:end - d * 86400 for d in LAGS}
    levels, counts = {}, {}
    for split, days in (("test", [0]), ("val", LAGS)):
        files = sorted((args.raw / split / "impressions").glob("part-*.parquet"))
        if len(files) != 64:
            raise ValueError("Incomplete native split")
        sums = {d:np.zeros(len(MEASURES)) for d in days}
        n, rows = 0, 0
        for part, file in enumerate(files):
            frame = pl.read_parquet(file, columns=COLUMNS)
            shard = query(frame, split, part)
            starts, sizes = shard.offset[:-1], np.diff(shard.offset)
            if shard.timestamp.min() < end:
                raise ValueError("Unexpected overlap with the end of training")
            original = donors.for_shard(shard)
            for d in days:
                graph = donors.for_shard(before(shard, cutoffs[d])) if d else original
                if np.any(graph[:, :2] > original[:, :2]):
                    raise ValueError("Removing the latest donors increased an item degree")
                flags = graph[:, [0, 1, 9]] > 0
                sums[d] += (np.add.reduceat(flags, starts, axis=0) / sizes[:, None]).sum(axis=0)
            n += len(frame)
            rows += len(original)
        if (n, rows) != {"test":(28595, 2904806), "val":validation.EXPECTED["all"]}[split]:
            raise ValueError("Incorrect split size in graph age match")
        counts[split] = dict(feeds=n, candidates=rows)
        levels[split] = {d:(v / n).tolist() for d, v in sums.items()}
    target = np.array(levels["test"][0])
    gaps = {d:np.abs(np.array(v) - target) for d,v in levels["val"].items()}
    chosen = min(LAGS, key=lambda d:float(gaps[d].mean()))
    report = dict(cutoffs=cutoffs, source_last_timestamp=last, graph_sha=donors.signature, counts=counts,
                  measures=MEASURES, levels=levels, selected_lag=chosen, absolute_gaps={d:v.tolist() for d,v in gaps.items()},
                  improves_all=bool(np.all(gaps[chosen] <= gaps[0])), selection="Lowest mean absolute coverage gap, equal weight per feed and measure")
    args.run.mkdir(parents=True, exist_ok=True)
    write_json(args.run / "match.json", report)
    write_json(HERE / "graph-age-match.json", report)
    print(chosen, levels, flush=True)


def score(args):
    match = json.loads((args.run / "match.json").read_text())
    chosen = match["selected_lag"]
    cutoff = match["cutoffs"][str(chosen)]
    source = copy(args)
    source.run = args.source
    data = train.Data(source)
    cfg = json.loads((source.run / "config.json").read_text())
    if cfg["graph_sha"] != match["graph_sha"] or data.donors.signature != cfg["graph_sha"]:
        raise ValueError("Donor index differs from coverage matching")
    model = train.make_model(cfg["width"], cfg["seed"], args.device)
    weight_sha = train.load_stats(source, model, args.step)
    pieces = []
    for part in range(len(data.files["val"])):
        shard, block, bank, bound = data.prepare(model, "val", part)
        altered = data.donors.for_shard(before(shard, cutoff))
        original = train.predict_shard(bound, shard, block, bank, args)
        delayed = train.BoundModel(model, torch.tensor(altered, device=args.device))
        changed = train.predict_shard(delayed, shard, block, bank, args)
        if not original.select(pool.KEYS).equals(changed.select(pool.KEYS)):
            raise ValueError("Comparison changed the candidate roster")
        pieces.append(original.with_columns(changed["score"].alias("delayed")))
    result = pl.concat(pieces).sort(pool.KEYS)
    path = args.run / f"mean-{args.step}-paired.parquet"
    stage = path.with_suffix(".partial")
    result.write_parquet(stage)
    stage.replace(path)
    frame = validation.align(validation.read_labels(args.raw), result)
    if not np.array_equal(frame.select(pool.KEYS).to_numpy(), result.select(pool.KEYS).to_numpy()):
        raise ValueError("Prediction and label keys differ")
    f, y, ts = [frame[k].to_numpy() for k in ("feed_id", "target", "timestamp")]
    starts, _ = offsets(f)
    native, delayed = [ndcg(f, y, result[k].to_numpy()) for k in ("score", "delayed")]
    buyers = flatten.read_feeds("val").select("feed_id","user_id").sort("feed_id")
    if not np.array_equal(f[starts], buyers["feed_id"].to_numpy()):
        raise ValueError("Scored validation feeds differ from the buyer roster")
    meta = json.loads((source.run / f"mean-{args.step}-val.json").read_text())
    origin_path = source.run / f"mean-{args.step}-val.parquet"
    if meta["model_sha256"] != weight_sha or meta["prediction_sha256"] != pool.digest(origin_path):
        raise ValueError("Unrecognized original source measurement")
    origin = pool.join_exact(frame, origin_path, "score", "stored")
    stored = ndcg(f, y, origin["stored"].to_numpy())
    t = ts[starts]
    waves = {}
    for name, use in (("all", np.ones(len(t), bool)), ("early", (t>validation.FIT_END) & (t<=validation.TUNE_END)),
                      ("late", t>validation.TUNE_END)):
        waves[name] = dict(feeds=int(use.sum()), source=float(native[use].mean()), delayed=float(delayed[use].mean()),
                           stored_source=float(stored[use].mean()),
                           paired=pool.pair(delayed[use], native[use], buyers["user_id"].to_numpy()[use], f[starts][use]))
    output = dict(matched=match["improves_all"], lag_days=chosen, checkpoint_sha=weight_sha, split="val",
                  prediction_sha=pool.digest(path), device=args.device, batch=args.microbatch, waves=waves)
    write_json(HERE / f"graph-age-{args.step}.json", output)
    print(waves, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("match", "score"))
    p.add_argument("--raw", type=Path, default=Path(".cache/target040/raw/competition"))
    p.add_argument("--donors", type=Path, default=Path(".cache/target040/donors"))
    p.add_argument("--source", type=Path, default=Path(".cache/target040/graph192-601"))
    p.add_argument("--run", type=Path, default=Path(".cache/target040/graph-age"))
    p.add_argument("--step", type=int, default=512)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--microbatch", type=int, default=24)
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.device == "cuda" and args.action == "score":
        torch.cuda.set_per_process_memory_fraction(min(1., 1.8 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    (match if args.action == "match" else score)(args)

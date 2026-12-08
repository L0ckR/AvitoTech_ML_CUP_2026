"""Evaluate the learned logging-domain embedding on short slates excluded from the source exploration detector."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from avito_ranker.data import flatten
from avito_ranker.model.ranker import RANDOM_ORDER

from experiments.target_039.large_signal_search.retrieved_history_ranker import inputs
from experiments.target_039.large_signal_search.retrieved_history_ranker.batching import budgeted_batches
from neural_prepare import write_json
from .. import validation
from ..swing.measure import ndcg, offsets
from . import pool, train
from .folds import save_frame


MIX = {"random": 1., "half": .5, "production": 0.}


@torch.inference_mode()
def short_scores(data, model):
    pieces = []
    for part in range(len(data.files["val"])):
        shard, block, bank, bound = data.prepare(model, "val", part)
        ids = np.flatnonzero(shard.size < 50)
        eligible = np.repeat(shard.size < 50, shard.size)
        scores = {name: np.full(len(shard.iid), np.nan, dtype="f4") for name in MIX}
        replayed = False
        for selected in budgeted_batches(shard, ids, 24, np.random.default_rng(42), False):
            batch = inputs.convert(block, selected, bank)
            dense = bound.dense_features(batch)
            rows = batch.candidate_row[batch.candidate_mask].cpu().numpy()
            for name, probability in MIX.items():
                regime = torch.tensor([1. - probability, probability, 0.], device=bank.device).expand(len(selected), 3)
                logits = bound(replace(batch, domain_mix=regime), dense)
                if name == "random" and not replayed:
                    torch.testing.assert_close(logits, bound(batch, dense), rtol=0, atol=0)
                    replayed = True
                scores[name][rows] = logits[batch.candidate_mask].cpu().numpy()
        if not all(np.array_equal(np.isfinite(s), eligible) for s in scores.values()):
            raise ValueError("Conditional inference must cover exactly the short slates")
        pieces.append(pl.DataFrame(dict(feed_id=np.repeat(shard.feed, shard.size)[eligible], item_id=shard.iid[eligible],
                                         **{k: v[eligible] for k, v in scores.items()})))
    return pl.concat(pieces).sort(pool.KEYS)


def run(args):
    cfg = json.loads((args.run / "config.json").read_text())
    data = train.Data(args)
    model = train.make_model(cfg["width"], cfg["seed"], args.device).eval()
    sha = train.load_stats(args, model, args.step)
    path = args.run / f"mean-{args.step}-val.parquet"
    proof = json.loads(path.with_suffix(".json").read_text())
    if (data.donors.signature != cfg["graph_sha"] or sha != proof["model_sha256"]
            or pool.digest(path) != proof["prediction_sha256"] or model.inference_domain != RANDOM_ORDER):
        raise ValueError("Unrecognized graph or reference prediction")
    records = short_scores(data, model)
    dest = args.run / f"short-domain-{args.step}.parquet"
    save_frame(records, dest)
    frame = validation.align(validation.read_labels(args.raw), pl.read_parquet(path))
    frame = frame.join(records, on=pool.KEYS, how="left", validate="1:1", maintain_order="left")
    f, y, t = [frame[k].to_numpy() for k in ("feed_id", "target", "timestamp")]
    starts, sizes = offsets(f)
    meta = flatten.read_feeds("val").select("feed_id", "user_id").sort("feed_id")
    if not np.array_equal(meta["feed_id"].to_numpy(), f[starts]) or (len(sizes), len(frame)) != validation.EXPECTED["all"]:
        raise ValueError("Incomplete official validation")
    expect = np.repeat(sizes < 50, sizes)
    values = {"stored": ndcg(f, y, frame["score"].to_numpy())}
    for name in MIX:
        arr = frame[name].to_numpy()
        if not np.array_equal(np.isfinite(arr), expect):
            raise ValueError("Selected short candidates differ from the underlying reference")
        values[name] = ndcg(f, y, np.where(expect, arr, frame["score"].to_numpy()))
    waves = {}
    t = t[starts]
    for wave, mask in (("all", np.ones(len(t), bool)), ("early", (t > validation.FIT_END) & (t <= validation.TUNE_END)),
                       ("late", t > validation.TUNE_END)):
        for segment, keep in (("all", mask), ("short", mask & (sizes < 50))):
            observed = {k: v[keep] for k, v in values.items()}
            buyers, feeds = meta["user_id"].to_numpy()[keep], f[starts][keep]
            waves[wave + "_" + segment] = dict(feeds=int(keep.sum()), ndcg={k: float(v.mean()) for k,v in observed.items()},
                paired={k: pool.pair(observed[k], observed["random"], buyers, feeds) for k in ("half", "production")})
    report = dict(checkpoint=sha, original_prediction=proof["prediction_sha256"], short_prediction=pool.digest(dest),
                  device=args.device, precision="float32", domain_random_weights=MIX, threshold=50, waves=waves)
    write_json(Path(__file__).with_name(f"short-domain-{args.step}.json"), report)
    print({k: v["ndcg"] for k, v in waves.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path(".cache/target040/raw/competition"))
    parser.add_argument("--donors", type=Path, default=Path(".cache/target040/donors"))
    parser.add_argument("--run", type=Path, default=Path(".cache/target040/graph192-601"))
    parser.add_argument("--step", type=int, default=512)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    run(args)

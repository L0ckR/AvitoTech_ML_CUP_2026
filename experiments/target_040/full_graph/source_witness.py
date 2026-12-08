"""Compare source-only checkpoint horizons on earlier, training-excluded buyers' feeds."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from avito_ranker.data import flatten
from avito_ranker.paths import path

from experiments.target_039.large_signal_search.retrieved_history_ranker import domain, inputs
from experiments.target_039.large_signal_search.retrieved_history_ranker.batching import budgeted_batches
from experiments.target_039.large_signal_search.retrieved_history_ranker.grouped_adaptation.dataset import Slates
from experiments.target_039.large_signal_search.retrieved_history_ranker.history import compact_block
from experiments.target_039.large_signal_search.retrieved_history_ranker.performance_audit.source_holdout import roster
from .. import raw_shards
from ..aligned_history.train import write_json
from ..donors import DonorIndex
from ..swing.measure import ndcg, offsets
from . import pool, train

HERE = Path(__file__).resolve().parent
CACHE = Path(".cache/target040/source-witness")
FEATURES = [f"f{i}" for i in range(1, 6)]


def flat(field, rows):
    return flatten.read_flat("train", field)[rows]


def candidates(feeds):
    sizes = feeds["M"].to_numpy().astype("i4")
    rows = flatten.rows_of_feeds(feeds["cand_off"].to_numpy(), sizes)
    fields = pl.DataFrame({k: flat("cand_" + k, rows) for k in FEATURES})
    groups = np.repeat(np.arange(len(feeds), dtype="i4"), sizes)
    rank = fields.with_columns(pl.Series("g", groups)).select(
        (pl.col(FEATURES).fill_nan(None).rank("average").over("g") * 2).fill_null(0).cast(pl.UInt16))
    subset = Slates(part=0, split="train", feed=feeds["feed_id"].to_numpy(), size=sizes,
                    offset=np.r_[0, np.cumsum(sizes, dtype="i8")], x=fields.to_numpy(order="c"),
                    cat=flat("cand_category_id", rows), idx=flat("cand_emb_idx", rows),
                    rank2=rank.to_numpy(order="c"))
    return subset, rows


def freeze():
    val, test = [flatten.read_feeds(s).select("user_id", "timestamp") for s in ("val", "test")]
    first = pl.concat([val, test]).filter(pl.col("user_id") > 0).group_by("user_id").agg(
        pl.col("timestamp").min().alias("first_evaluation"))
    prior = flatten.read_feeds("train").join(first, on="user_id", validate="m:1")
    if len(prior) != 20374 or not (prior["timestamp"] < prior["first_evaluation"]).all():
        raise ValueError("Source exclusion or train-before-evaluation condition differs")
    files = sorted((path("data.competition") / "train/impressions").glob("part-*.parquet"))
    native = pl.read_parquet(files, columns=["feed_id"]).with_row_index("native")
    prior = prior.join(native, on="feed_id", validate="1:1").sort("native").with_columns(
        pl.col("user_id").is_in(val["user_id"].unique().implode()).alias("belongs_to_val"))
    s, rows = candidates(prior)
    s.pos = flat("cand_pos", rows)
    cfg, revision = domain.calibration()
    z, gap, valid, _ = domain.statistics(s, cfg["proxy"])
    probability = domain.posterior(z, domain.stratum(s.size, gap), cfg["mixture"])
    probability[~valid] = 0
    prior = prior.with_columns(pl.Series("p_random", probability))
    primary = prior.filter(pl.col("p_random") >= roster.PRIMARY_P)
    reference = json.loads((roster.HERE / "roster.json").read_text())
    original = prior.filter("belongs_to_val")
    original_primary = primary.filter("belongs_to_val")
    for frame, sha in ((original, reference["arrays"]["feed_id"]["sha256"]),
                       (original_primary, reference["primary_source_feed_order_sha256"])):
        if roster.digest(frame["feed_id"].to_numpy().astype("<i4")) != sha:
            raise ValueError("Historical reference roster differs")
    if len(original_primary.filter(pl.col("p_random") >= roster.SECONDARY_P)) != 115:
        raise ValueError("Historical sensitivity roster differs")
    excluded = first["user_id"].sort().to_numpy()
    receipt = dict(before_evaluation=len(prior), original=len(original), primary=len(primary),
                   original_primary=len(original_primary), test_only_primary=len(primary)-len(original_primary),
                   excluded_sha=hashlib.sha256(excluded.tobytes()).hexdigest(),
                   native_primary_sha256=roster.digest(primary["feed_id"].to_numpy().astype("<i4")),
                   original_primary_sha256=reference["primary_source_feed_order_sha256"],
                   calibration_sha256=revision, minimum_length=roster.MIN_LENGTH,
                   primary_probability=roster.PRIMARY_P, sensitivity_probability=roster.SECONDARY_P)
    CACHE.mkdir(parents=True, exist_ok=True)
    primary.write_parquet(CACHE / "primary.parquet")
    receipt["primary_file_sha256"] = train.digest(CACHE / "primary.parquet")
    write_json(CACHE / "roster.json", receipt)
    return primary, receipt


def inference_inputs(feeds):
    s, rows = candidates(feeds)
    s.iid, s.uid, s.timestamp = flat("cand_item_id", rows), feeds["user_id"].to_numpy(), feeds["timestamp"].to_numpy()
    s.user = flat("user_emb", feeds["fidx"].to_numpy())
    s.hlen = feeds["H"].to_numpy().astype("i2")
    events = flatten.rows_of_feeds(feeds["hist_off"].to_numpy(), s.hlen)
    positions = np.arange(256)[None, :] < s.hlen[:, None]
    for attr, field in (("hidx","emb_idx"), ("hid","item_id"), ("hcat","category_id"),
                        ("htype","event_type"), ("hsource","event_source")):
        values = flat("hist_" + field, events)
        padded = np.full(positions.shape, -1 if attr == "hidx" else 0, dtype=values.dtype)
        padded[positions] = values
        setattr(s, attr, padded)
    s.pos = np.full(len(rows), -1, dtype="i2")
    s.pos_cell = np.zeros(len(rows), dtype="u2")
    s.target = np.zeros(len(rows), dtype="i1")
    return s, rows


@torch.inference_mode()
def forecast(model, s, block, bank, device):
    model.eval()
    scores = np.full(len(s.iid), np.nan, dtype="f4")
    for ids in budgeted_batches(s, np.arange(len(s)), 24, np.random.default_rng(42), False):
        batch = replace(inputs.convert(block, ids, bank), target=None, position=None, domain_mix=None)
        dense = model.dense_features(batch)
        with torch.autocast(device, dtype=torch.bfloat16):
            logits = model(batch, dense)
        mask = batch.candidate_mask
        scores[batch.candidate_row[mask].cpu().numpy()] = logits[mask].float().cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Incomplete predictions on earlier source impressions")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path(".cache/target040/graph192-601"))
    parser.add_argument("--steps", nargs="+", type=int, default=[64,128,256])
    parser.add_argument("--device", choices=["cuda","cpu"], default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if (CACHE / "roster.json").exists():
        receipt = json.loads((CACHE / "roster.json").read_text())
        if train.digest(CACHE / "primary.parquet") != receipt["primary_file_sha256"]:
            raise ValueError("Frozen roster has changed")
        feeds = pl.read_parquet(CACHE / "primary.parquet")
    else:
        feeds, receipt = freeze()
    config = json.loads((args.run / "config.json").read_text())
    if config["excluded_sha"] != receipt["excluded_sha"]:
        raise ValueError("These buyers were not all excluded by the ranker")
    s, rows = inference_inputs(feeds)
    donors = DonorIndex()
    if config["graph_sha"] != donors.signature:
        raise ValueError("Checkpoint donor index differs from this lookup")
    graph = torch.as_tensor(donors.for_shard(s, cache=False), device=args.device)
    block, bank = compact_block(s, raw_shards.vectors(path("data.competition"), "train"), args.device)
    model = train.make_model(config["width"], config["seed"], args.device)
    bound = train.BoundModel(model, graph)
    pred = pl.DataFrame(dict(feed_id=np.repeat(s.feed, s.size), item_id=s.iid))
    if pred.unique().height != pred.height:
        raise ValueError("Repeated feed-item pair in source witness")
    checkpoints = {}
    for step in args.steps:
        checkpoints[str(step)] = train.load_stats(args, model, step)
        pred = pred.with_columns(pl.Series(str(step), forecast(bound, s, block, bank, args.device)))
    # Labels enter only after the roster, features, and predictions have been fixed.
    pred = pred.with_columns(pl.Series("y", flat("cand_target", rows))).sort("feed_id", "item_id")
    f, y = pred["feed_id"].to_numpy(), pred["y"].to_numpy()
    starts, _ = offsets(f)
    meta = feeds.sort("feed_id")
    if not np.array_equal(f[starts], meta["feed_id"].to_numpy()):
        raise ValueError("Scored feeds disagree with the roster")
    values = {k: ndcg(f, y, pred[k].to_numpy()) for k in checkpoints}
    user, val, prob = [meta[k].to_numpy() for k in ("user_id", "belongs_to_val", "p_random")]
    cohorts = {}
    for name, group in (("original_val", val), ("test_only", ~val)):
        for cut, eligible in (("primary", group), ("strict", group & (prob >= roster.SECONDARY_P))):
            cohort = name + "_" + cut
            cohorts[cohort] = dict(feeds=int(eligible.sum()), buyers=int(np.unique(user[eligible]).size),
                candidates=int(meta["M"].to_numpy()[eligible].sum()),
                ndcg={k: float(v[eligible].mean()) for k, v in values.items()},
                paired={f"{b}_minus_{a}": pool.pair(values[str(b)][eligible], values[str(a)][eligible],
                            user[eligible], f[starts][eligible]) for a, b in zip(args.steps, args.steps[1:])})
    report = dict(roster=receipt, checkpoint_sha256=checkpoints, cohorts=cohorts, device=args.device,
                  evaluation="Logged train clicks of known excluded buyers before their first official evaluation. "
                             "The position-based posterior is a proxy for randomized display.")
    write_json(HERE / f"source-witness-{args.steps[-1]}.json", report)
    print({k:(c["feeds"], c["ndcg"]) for k,c in cohorts.items()}, flush=True)


if __name__ == "__main__":
    main()

"""Compare equal-budget updates on production feeds at three levels of domain overlap."""

import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import lightgbm as lgb
import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.neural_fulltrain_20261117.compare import digest
from experiments.target_039.architecture.domain_overlap import VALIDATION, summarize, origin_probability
from experiments.target_039.hard_negatives.measure import FrozenScorer, score
from experiments.target_039.observation_model.neural_cache import SOURCE, load_data
from experiments.target_039.terminal_mask.measure import (
    ABSOLUTE_BOUNDS, ANCHOR, FEATURES, SEED, VAL, WIDTH_BOUNDS, batches_for, evaluate,
)
from experiments.target_039.user_state_transition.regression import INVENTORY, ITEMS
from features import candidate_features
from neural_data import collate_feeds
from neural_model import HistoryRanker, ranking_loss
from neural_train import FIT_END, TUNE_END

DENSITY = Path("/tmp/avito-039-frozen-density")
ARMS = ("near", "middle", "far")
DENSITY_BOUNDS = (0.2, 0.5)


def raw_groups():
    fit = json.loads((DENSITY / "density-fit.json").read_text())
    density = DENSITY / "density.txt"
    if digest(density) != fit["model_sha256"]:
        raise ValueError("The origin classifier differs from its frozen specification")
    classifier = lgb.Booster(model_file=str(density))
    source = [(name, Path(data["path"])) for name, data in sorted(json.loads(INVENTORY.read_text()).items())
              if name not in fit["production_fit_shards"]]
    paths = [path for _, path in source]
    r_sources = sorted(VALIDATION.glob("*.parquet"))
    r_domains = summarize(r_sources).sort("feed_id")
    r_prob = origin_probability(classifier, r_domains)
    held_users = pl.scan_parquet(r_sources).filter((pl.col("timestamp") > FIT_END) & (pl.col("user_id") > 0))
    held_users = held_users.select("user_id").unique().collect()["user_id"].to_list()
    opponents = r_domains.with_columns(pl.Series("domain_probability", r_prob))

    domains = summarize(paths).sort("feed_id")
    domains = domains.with_columns(pl.Series("domain_probability", origin_probability(classifier, domains)))
    source_parts = {str(path): name for name, path in source}
    rows = (pl.scan_parquet(paths, include_file_paths="source_path")
            .select("feed_id", "user_id", "source_path", "pos", "target").explode("pos", "target")
            .group_by("feed_id").agg(
                pl.col("user_id").first(), pl.col("source_path").first(),
                (pl.col("pos").is_not_null() & (pl.col("pos") >= 0)).all().alias("valid_positions"),
                pl.col("target").sum().alias("positives"),
                pl.col("pos").max().alias("maximum_position"),
                pl.col("pos").filter(pl.col("target") > 0).min().alias("first_positive"),
                pl.col("pos").filter(pl.col("target") > 0).max().alias("last_positive"))
            .collect())
    if len(rows) != len(domains) or not rows["valid_positions"].all():
        raise ValueError("Expected unique production feeds and nonnegative displayed positions")
    pool = domains.join(rows, on="feed_id", how="left", validate="1:1", maintain_order="left")
    if pool["source_path"].null_count() or (pool["positives"] <= 0).any():
        raise ValueError("Missing matching data or empty positive slate")
    pool = pool.filter(~pl.col("user_id").is_in(held_users))
    near_val = {name: {"feeds": int(mask.sum()), "near_fraction": float((r_prob[mask] >= 0.5).mean())}
                for name, mask in (("fit", (r_domains["timestamp"] <= FIT_END).to_numpy()),
                                   ("early", ((r_domains["timestamp"] > FIT_END) & (r_domains["timestamp"] <= TUNE_END)).to_numpy()),
                                   ("late", (r_domains["timestamp"] > TUNE_END).to_numpy()))}
    return pool, opponents, source_parts, near_val


def matched_samples(pool, reference, take):
    matrix = pool.select("candidate_count", "positives",
                         (pl.col("timestamp") // 86400).alias("production_day"),
                         (pl.col("maximum_position") < 30).alias("special_terminal"),
                         (pl.col("last_positive") == pl.col("maximum_position") -
                          pl.when(pl.col("maximum_position") < 30).then(2).otherwise(0)).alias("positive_is_terminal"))
    first_bins = np.searchsorted(ABSOLUTE_BOUNDS, pool["first_positive"].to_numpy())
    probability = pool["domain_probability"].to_numpy()
    domain_groups = len(ARMS) - 1 - np.searchsorted(DENSITY_BOUNDS, probability, side="right")
    groups = defaultdict(lambda: ([], [], []))
    for index, (row, first_bin, domain) in enumerate(zip(matrix.iter_rows(), first_bins, domain_groups)):
        groups[(*row, int(first_bin))][int(domain)].append(index)
    rng = np.random.default_rng(SEED)
    matched = []
    for bucket in groups.values():
        count = min(map(len, bucket))
        if count:
            matched.append(np.column_stack([rng.permutation(indices)[:count] for indices in bucket]))
    matched = np.concatenate(matched)
    if len(matched) < take:
        raise ValueError(f"Matching on the declared strata provides only {len(matched)} triplets")
    widths = np.searchsorted(WIDTH_BOUNDS, pool["candidate_count"].to_numpy()[matched[:, 0]])
    multiple = pool["positives"].to_numpy()[matched[:, 0]] > 1
    target_widths = np.searchsorted(WIDTH_BOUNDS, reference["candidate_count"].to_numpy())
    target_multiple = reference["positives"].to_numpy() > 1
    counts = len(WIDTH_BOUNDS) + 1
    desired = rng.multinomial(take, np.bincount(2 * target_widths + target_multiple, minlength=2 * counts)
                              / len(reference)).reshape(counts, 2)
    available = np.bincount(2 * widths + multiple, minlength=2 * counts).reshape(counts, 2)
    selected_parts = []
    for band, joint_target in enumerate(desired):
        indices = np.flatnonzero(widths == band)
        picked = []
        for response_group, target_count in enumerate(joint_target):
            eligible = indices[multiple[indices] == bool(response_group)]
            picked.append(rng.choice(eligible, min(target_count, len(eligible)), replace=False))
        chosen_here = np.concatenate(picked)
        vacant = min(joint_target.sum(), len(indices)) - len(chosen_here)
        if vacant:
            remainder = np.setdiff1d(indices, chosen_here)
            chosen_here = np.r_[chosen_here, rng.choice(remainder, vacant, replace=False)]
        selected_parts.append(chosen_here)
    chosen = np.concatenate(selected_parts)
    if len(chosen) < take:
        remaining = np.setdiff1d(np.arange(len(matched)), chosen)
        chosen = np.r_[chosen, rng.choice(remaining, take - len(chosen), replace=False)]
    selected = matched[chosen]
    records = pool["feed_id"].to_numpy()[selected]
    if np.unique(records).size != records.size:
        raise ValueError("A training slate was reused in the matched triplets")
    balance = {}
    for j, arm in enumerate(ARMS):
        active = pool[selected[:, j]]
        balance[arm] = {
            "pool_feeds": int((domain_groups == j).sum()),
            "sample_probability_quantiles": np.quantile(probability[selected[:, j]], (0.1, 0.5, 0.9)).tolist(),
            "mean_candidates": active["candidate_count"].mean(), "mean_positives": active["positives"].mean(),
            "mean_first_positive_position": active["first_positive"].mean(),
            "mean_history_length": active["history_length"].mean(),
        }
    return records, {"available_matched_triplets": len(matched), "matched_training_feeds_per_arm": len(records),
                     "eligible_production_feeds": len(pool), "arms": balance,
                     "width_upper_bounds": list(WIDTH_BOUNDS), "available_by_width_and_multiple": available.tolist(),
                     "requested_by_width_and_multiple": desired.tolist(),
                     "selected_by_width_and_multiple": np.bincount(2 * widths[chosen] + multiple[chosen], minlength=2 * counts).reshape(counts, 2).tolist(),
                     "randomized_fit_mean_width": reference["candidate_count"].mean(),
                     "randomized_fit_multi_positive_share": float(target_multiple.mean()),
                     "matched_multi_positive_share": float(multiple[chosen].mean())}


def load_production(anchor, paths, records, scratch):
    selected = records.ravel().tolist()
    raw = scratch / "production.parquet"
    pl.scan_parquet(paths).filter(pl.col("feed_id").is_in(selected)).sink_parquet(raw)
    meta = json.loads((ITEMS / "data.meta").read_text())
    vectors = np.memmap(ITEMS / "data.memmap", mode="r", dtype=meta["dtype"],
                        shape=tuple(meta["shape"]), order=meta["order"])
    data = load_data(SOURCE, candidate_features(raw, vectors), anchor, files=[raw])
    indices = {i: j for j, i in enumerate(data.feeds["feed_id"].to_list())}
    if set(indices) != set(selected):
        raise ValueError("Missing raw candidates while loading the matched samples")
    return data, np.asarray([indices[key] for key in selected], dtype=np.int64).reshape(records.shape)


def fit(scorer, heads, data, plans, position_bias=None):
    optimizers = {arm: torch.optim.AdamW(head.parameters(), lr=0.0001, weight_decay=0.01)
                  for arm, head in heads.items()}
    losses = {arm: [] for arm in ARMS}
    bounds = torch.tensor(ABSOLUTE_BOUNDS)
    for head in heads.values():
        head.train()
    for step, indices in enumerate(plans):
        stages = [indices[:, j] for j in range(len(ARMS))] if position_bias is not None else [indices]
        inputs = []
        for group in stages:
            batch = collate_feeds([data[int(i)] for i in group])
            hidden, _ = scorer(batch)
            inputs.append((batch, hidden))
        for j, (arm, head) in enumerate(heads.items()):
            batch, hidden = inputs[j] if position_bias is not None else inputs[0]
            torch.manual_seed(SEED + int(position_bias is None) * 100_000 + step)
            optimizer = optimizers[arm]
            optimizer.zero_grad(set_to_none=True)
            scores = head(hidden).squeeze(-1)
            if position_bias is not None:
                scores = scores + position_bias[torch.bucketize(batch["position"].contiguous(), bounds)]
            loss = ranking_loss(scores, batch["target"], batch["candidate_padding"], "listnet")
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite loss for {arm} at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses[arm].append(float(loss.detach()))
        if (step + 1) % 64 == 0 or step + 1 == len(plans):
            print(json.dumps({"stage": "randomized" if position_bias is None else "production",
                              "steps": step + 1, "total_steps": len(plans)}), flush=True)
    return {arm: {"steps": len(values), "mean_listnet": float(np.mean(values))} for arm, values in losses.items()}


def run(args):
    started = time.monotonic()
    torch.set_num_threads(args.threads)
    pool, r_domain, sources, val_balance = raw_groups()
    counts = (pl.scan_parquet(sorted(VALIDATION.glob("*.parquet"))).filter(pl.col("timestamp") <= FIT_END)
              .select("feed_id", pl.col("target").list.sum().alias("positives")).collect())
    reference = r_domain.filter(pl.col("timestamp") <= FIT_END).join(counts, on="feed_id", validate="1:1")
    if len(reference) != 7543:
        raise ValueError("Missing randomized training feeds for the production sample quotas")
    records, support = matched_samples(pool, reference, args.feeds_per_arm)
    support["randomized_domain_support"] = val_balance
    support["source_shards"] = list(sources.values())
    print(json.dumps({key: value for key, value in support.items() if key != "source_shards"}), flush=True)
    if args.support_only:
        return support
    anchor = torch.load(ANCHOR, map_location="cpu", weights_only=True)
    pos = json.loads(ANCHOR.with_name("run.json").read_text())["pretraining"]
    if anchor["epoch"] != 0 or pos["position_upper_bounds"] != list(ABSOLUTE_BOUNDS):
        raise ValueError("Expected original stage-zero checkpoint")
    with TemporaryDirectory(prefix="avito-matched-production-domains-") as scratch:
        production, matched = load_production(anchor, list(map(Path, sources)), records, Path(scratch))
    randomized = load_data(VAL, FEATURES, anchor)
    timestamps = randomized.feeds["timestamp"].to_numpy()
    r_fit = np.flatnonzero(timestamps <= FIT_END)
    held = np.flatnonzero(timestamps > FIT_END)
    if (len(r_fit), len(held)) != (7543, 6880) or production.feeds["timestamp"].max() >= timestamps.min():
        raise ValueError("Unexpected time split between production and randomized feeds")
    segments = (r_domain.filter(pl.col("timestamp") > FIT_END).select(
        "feed_id", (pl.col("domain_probability") >= 0.5).alias("near"),
        (pl.col("domain_probability") < 0.5).alias("outside"))).sort("feed_id")
    model = HistoryRanker(**anchor["model_params"])
    model.load_state_dict(anchor["state_dict"])
    heads = {arm: deepcopy(model.head) for arm in ARMS}
    scorer = FrozenScorer(model)
    lookup = {row[0]: row for row in matched}
    draws = batches_for(production, matched[:, 0], args.batch_size, SEED)
    p_plan = [np.stack([lookup[i] for i in draw]) for draw in draws]
    p_train = fit(scorer, heads, production, p_plan, torch.tensor(pos["position_bias"]))
    pairs = (("near", "middle"), ("near", "far"), ("middle", "far"),
             ("preserve_sid_near", "preserve_sid_middle"), ("preserve_sid_near", "preserve_sid_far"),
             ("preserve_sid_near", "sid"), ("preserve_sid_middle", "sid"), ("preserve_sid_far", "sid"))
    before = evaluate(randomized, score(scorer, heads, randomized, held, args.batch_size), pairs, segments)
    r_train = fit(scorer, heads, randomized, batches_for(randomized, r_fit, args.batch_size, SEED + 1))
    after = evaluate(randomized, score(scorer, heads, randomized, held, args.batch_size), pairs, segments)
    return {"support": support, "production_training": p_train, "randomized_training": r_train,
            "checkpoint_sha256": digest(ANCHOR), "domain_classifier_sha256": digest(DENSITY / "density.txt"),
            "before_adaptation": before, "after_adaptation": after, "elapsed_seconds": time.monotonic() - started}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--feeds-per-arm", type=int, default=6144)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--support-only", action="store_true")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n")

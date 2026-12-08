"""Use observed future embedding changes as supervision for earlier visible offers."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import polars as pl
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.neural_fulltrain_20261117.compare import digest, paired_bootstrap
from experiments.target_039.hard_negatives.measure import FrozenScorer, score
from experiments.target_039.observation_model.neural_cache import SOURCE, load_data
from experiments.target_039.terminal_mask.measure import (
    ABSOLUTE_BOUNDS, ANCHOR, FEATURES, SEED, VAL, batches_for, evaluate,
)
from experiments.target_039.user_state_transition.regression import (
    CUT, HIST, INVENTORY, ITEMS, features, shuffled_targets, tangent, unit,
)
from features import candidate_features
from neural_data import collate_feeds
from neural_model import HistoryRanker, ranking_loss
from neural_train import FIT_END

ARMS = ("listnet", "shuffled", "observed")
UPDATE_SCALE = 2.0
STATE_WEIGHT = 0.5
PRODUCTION_EPOCHS = 2
TARGET_TEMPERATURE = 8.0


def production_data(anchor, roster_path, scratch):
    metadata = json.loads((ITEMS / "data.meta").read_text())
    vectors = np.memmap(ITEMS / "data.memmap", mode="r", dtype=metadata["dtype"],
                        shape=tuple(metadata["shape"]), order=metadata["order"])
    roster = (pl.read_parquet(roster_path)
              .filter((pl.col("prior_ts") >= CUT) | (pl.col("later_ts") < CUT))
              .sort("prior_ts", "prior_feed", "later_feed")
              .unique("user_id", keep="first", maintain_order=True))
    prior = roster["prior_feed"].to_list()
    later = roster["later_feed"].to_list()
    sources = [Path(info["path"]) for info in json.loads(INVENTORY.read_text()).values()]
    scan = pl.scan_parquet(sources)
    before = scan.filter(pl.col("feed_id").is_in(prior)).collect()
    after = scan.filter(pl.col("feed_id").is_in(later)).select(
        "feed_id", "user_id", "timestamp", "user_embedding").collect()
    snapshots = {}
    for frame, expected in ((before, prior), (after, later)):
        if len(frame) != len(expected) or set(frame["feed_id"]) != set(expected):
            raise ValueError("Missing or repeated original snapshots")
        snapshots[len(snapshots)] = {r["feed_id"]: r for r in frame.iter_rows(named=True)}
    records = {}
    for row in roster.iter_rows(named=True):
        p = snapshots[0][row["prior_feed"]]
        q = snapshots[1][row["later_feed"]]
        if not (p["timestamp"] == row["prior_ts"] < row["later_ts"] == q["timestamp"]
                and 0 < q["timestamp"] - p["timestamp"] <= 86400
                and p["user_id"] == q["user_id"] == row["user_id"] > 0):
            raise ValueError("Invalid chronology or provenance of a state pair")
        context = features(p["user_embedding"], p[HIST][:40], vectors)
        following = unit(np.asarray(q["user_embedding"], dtype=np.float32))
        if context is None or not following.any():
            continue
        original, recent, _ = context
        change = tangent(following, original)
        magnitude = float(np.linalg.norm(change))
        if magnitude >= 1e-6:
            records[p["feed_id"]] = (original, recent, change / magnitude, magnitude,
                                      q["timestamp"] - p["timestamp"], q["timestamp"] < CUT)
    raw = scratch / "snapshots.parquet"
    before.filter(pl.col("feed_id").is_in(list(records))).write_parquet(raw)
    numeric = candidate_features(raw, vectors)
    data = load_data(SOURCE, numeric, anchor, files=[raw])
    rows = [records[key] for key in data.feeds["feed_id"]]
    original, recent, actual, magnitude, elapsed, fit = (np.asarray(column) for column in zip(*rows))
    if len(np.unique(data.feeds["user_id"].to_numpy())) != len(data):
        raise ValueError("A user occurs more than once in the pretraining or held slate pairs")
    if (int(fit.sum()), int((~fit).sum())) != (1212, 640):
        raise ValueError("Unexpected original-vector support or temporal split")
    alpha = float((recent[fit] * actual[fit]).sum(axis=1).mean())
    history = alpha * recent
    residual = actual[fit] - history[fit]
    shuffled, permuted = shuffled_targets(residual, elapsed[fit], magnitude[fit])
    shuffled = unit(tangent(shuffled, original[fit])) * np.linalg.norm(shuffled, axis=1, keepdims=True)
    placebo = np.zeros_like(actual)
    placebo[fit] = history[fit] + shuffled
    return data, {
        "fit": fit, "elapsed": elapsed, "alpha": alpha, "permuted_fit_pairs": permuted,
        "observed": torch.from_numpy(actual), "shuffled": torch.from_numpy(placebo),
        "history": torch.from_numpy(history),
    }


def centered_candidate_tangents(batch):
    user = F.normalize(batch["user_embedding"], dim=1)[:, None]
    items = F.normalize(batch["candidate_embeddings"], dim=2)
    tangents = items - (items * user).sum(dim=2, keepdim=True) * user
    valid = ~batch["candidate_padding"]
    tangents = tangents.masked_fill(~valid[:, :, None], 0)
    mean = tangents.sum(dim=1, keepdim=True) / valid.sum(dim=1)[:, None, None]
    return (tangents - mean).masked_fill(~valid[:, :, None], 0)


def reconstruct(scores, padding, tangents, history):
    weights = torch.softmax(scores.masked_fill(padding, -torch.inf), dim=1)
    return history + UPDATE_SCALE * (weights[:, :, None] * tangents).sum(dim=1)


def reweight_positives(targets, padding, tangents, residual):
    positives = (targets > 0) & ~padding
    alignment = TARGET_TEMPERATURE * (tangents * residual[:, None]).sum(dim=2)
    inferred = torch.softmax(alignment.masked_fill(~positives, -1e9), dim=1).masked_fill(~positives, 0)
    uniform = positives / positives.sum(dim=1, keepdim=True).clamp_min(1)
    return (uniform + inferred) / 2


def fit(scorer, heads, data, plan, state=None, position_bias=None, objective="reconstruct"):
    optimizers = {arm: torch.optim.AdamW(head.parameters(), lr=0.0001, weight_decay=0.01)
                  for arm, head in heads.items()}
    terms = {arm: [] for arm in ARMS}
    bounds = torch.tensor(ABSOLUTE_BOUNDS)
    for head in heads.values():
        head.train()
    for step, indices in enumerate(plan):
        batch = collate_feeds([data[int(i)] for i in indices])
        hidden, _ = scorer(batch)
        padding = batch["candidate_padding"]
        if state is not None:
            tangents = centered_candidate_tangents(batch)
            history = state["history"][indices]
            offset = position_bias[torch.bucketize(batch["position"].contiguous(), bounds)]
        for arm, head in heads.items():
            torch.manual_seed(SEED + 100_000 * (state is None) + step)
            optimizer = optimizers[arm]
            optimizer.zero_grad(set_to_none=True)
            scores = head(hidden).squeeze(-1)
            targets = batch["target"]
            state_error = scores.new_zeros(())
            if state is not None:
                scores = scores + offset
                if arm != "listnet":
                    outcome = state[arm][indices]
                    if objective == "positive_weights":
                        targets = reweight_positives(targets, padding, tangents, outcome - history)
                    else:
                        forecast = reconstruct(scores, padding, tangents, history)
                        state_error = (forecast - outcome).square().sum(dim=1).mean()
            listwise = ranking_loss(scores, targets, padding, "listnet")
            loss = listwise + STATE_WEIGHT * state_error
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite loss for {arm} at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            terms[arm].append((float(listwise.detach()), float(state_error.detach())))
        if (step + 1) % 64 == 0 or step + 1 == len(plan):
            print(json.dumps({"stage": "randomized" if state is None else "production",
                              "steps": step + 1, "total_steps": len(plan)}), flush=True)
    return {arm: {"steps": len(values), "mean_listnet": float(np.mean(values, axis=0)[0]),
                  "mean_state_error": float(np.mean(values, axis=0)[1])} for arm, values in terms.items()}


@torch.no_grad()
def check_source_forecast(scorer, heads, data, state, position_bias, batch_size):
    held = np.flatnonzero(~state["fit"])
    users = data.feeds["user_id"].to_numpy()[held]
    values = {arm: [] for arm in ARMS}
    bounds = torch.tensor(ABSOLUTE_BOUNDS)
    for head in heads.values():
        head.eval()
    for start in range(0, len(held), batch_size):
        indices = held[start:start + batch_size]
        batch = collate_feeds([data[int(i)] for i in indices])
        hidden, _ = scorer(batch)
        tangents = centered_candidate_tangents(batch)
        offset = position_bias[torch.bucketize(batch["position"].contiguous(), bounds)]
        for arm, head in heads.items():
            scores = head(hidden).squeeze(-1) + offset
            predicted = reconstruct(scores, batch["candidate_padding"], tangents, state["history"][indices])
            cosine = F.cosine_similarity(predicted, state["observed"][indices], dim=1)
            values[arm].extend(cosine.numpy())
    arrays = {arm: np.asarray(value) for arm, value in values.items()}
    hourly = state["elapsed"][held] <= 3600
    report = {}
    for name, mask in (("all", np.ones(len(held), dtype=bool)), ("within_hour", hourly)):
        comparisons = {}
        for control in ("shuffled", "listnet"):
            delta = (arrays["observed"] - arrays[control])[mask]
            comparison = paired_bootstrap(delta, users[mask])
            comparisons[f"observed_vs_{control}"] = {
                "delta_cosine": comparison["delta_ndcg"], "ci95": comparison["ci95"],
            }
        report[name] = {"users": int(mask.sum()), "cosines": {a: float(v[mask].mean()) for a, v in arrays.items()},
                        "comparisons": comparisons}
    return report


def run(args):
    torch.set_num_threads(args.threads)
    started = time.monotonic()
    anchor = torch.load(ANCHOR, map_location="cpu", weights_only=True)
    position = json.loads(ANCHOR.with_name("run.json").read_text())["pretraining"]
    if anchor["epoch"] != 0 or position["position_upper_bounds"] != list(ABSOLUTE_BOUNDS):
        raise ValueError("Expected the original production checkpoint and position offsets")
    bias = torch.tensor(position["position_bias"])
    with TemporaryDirectory(prefix="avito-candidate-state-") as scratch:
        production, state = production_data(anchor, args.pair_roster, Path(scratch))
    randomized = load_data(VAL, FEATURES, anchor)
    if production.feeds["timestamp"].max() >= randomized.feeds["timestamp"].min():
        raise ValueError("Production snapshots must precede randomized feeds")
    fitting = randomized.feeds["timestamp"].to_numpy() <= FIT_END
    p_indices = np.flatnonzero(state["fit"])
    if (int(fitting.sum()), int((~fitting).sum())) != (7543, 6880):
        raise ValueError("Unexpected official randomized time split")
    coverage = {"production_feeds": len(production), "production_fit": len(p_indices),
                "production_held": int((~state["fit"]).sum()),
                "production_fit_within_hour": int((state["elapsed"][p_indices] <= 3600).sum()),
                "permuted_fit_pairs": state["permuted_fit_pairs"]}
    counts = np.add.reduceat((production.targets.numpy() > 0).astype(np.int32), production.offsets[:-1])
    coverage["production_fit_with_multiple_positives"] = int((counts[p_indices] > 1).sum())
    print(json.dumps(coverage), flush=True)
    base = HistoryRanker(**anchor["model_params"])
    base.load_state_dict(anchor["state_dict"])
    heads = {arm: deepcopy(base.head) for arm in ARMS}
    scorer = FrozenScorer(base)
    p_plan = [ids for epoch in range(PRODUCTION_EPOCHS)
              for ids in batches_for(production, p_indices, args.batch_size, SEED + epoch)]
    p_steps = fit(scorer, heads, production, p_plan, state, bias, args.objective)
    forecast = check_source_forecast(scorer, heads, production, state, bias, args.batch_size)
    print(json.dumps({"production_forecast": forecast}), flush=True)
    comparisons = (
        ("observed", "shuffled"), ("observed", "listnet"),
        ("preserve_sid_observed", "preserve_sid_shuffled"),
        ("preserve_sid_observed", "preserve_sid_listnet"),
        ("preserve_sid_observed", "sid"), ("preserve_sid_listnet", "sid"),
    )
    held = np.flatnonzero(~fitting)
    before = evaluate(randomized, score(scorer, heads, randomized, held, args.batch_size), comparisons)
    print(json.dumps({"randomized_scored": "before_adaptation", "feeds": len(held)}), flush=True)
    r_plan = batches_for(randomized, np.flatnonzero(fitting), args.batch_size, SEED + PRODUCTION_EPOCHS)
    r_steps = fit(scorer, heads, randomized, r_plan)
    after = evaluate(randomized, score(scorer, heads, randomized, held, args.batch_size), comparisons)
    return {
        "seed": SEED, "checkpoint_sha256": digest(ANCHOR), "inventory_sha256": digest(INVENTORY),
        "pair_roster_sha256": digest(args.pair_roster), "batch_size": args.batch_size,
        "coverage": coverage, "history_weight": state["alpha"],
        "update_scale": UPDATE_SCALE, "state_weight": STATE_WEIGHT,
        "production_objective": args.objective, "target_temperature": TARGET_TEMPERATURE,
        "production_training": p_steps, "randomized_training": r_steps,
        "production_forecast": forecast, "randomized_before": before, "randomized_after": after,
        "elapsed_seconds": time.monotonic() - started,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pair-roster", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--batch-size", type=int, default=32)
    cli.add_argument("--threads", type=int, default=5)
    cli.add_argument("--objective", choices=("reconstruct", "positive_weights"), default="reconstruct")
    args = cli.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n")

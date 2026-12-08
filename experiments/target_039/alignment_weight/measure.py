"""Compare equally sized last-layer steps with randomized-gradient example weights."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from experiments.target_039.frozen_readout.measure import ANCHOR, ranked, representations
from experiments.target_039.gradient_probe.measure import FEATURES, PROD, VAL, data
from experiments.target_039.retrieval.measure import FIT_END, KEYS, R02, TUNE_END
from experiments.target_039.retrieval.measure import ordinal, paired_statistics, per_feed_ndcg
from neural_data import collate_feeds
from neural_model import HistoryRanker

BATCH = 16
STEP_NORM = 0.10
SEED = 942


def positive_gradients(hidden, logit, target, counts):
    starts = np.r_[0, counts.cumsum()[:-1]]
    mean = np.exp(logit - np.repeat(np.maximum.reduceat(logit, starts), counts))
    probability = mean / np.repeat(np.add.reduceat(mean, starts), counts)
    expectation = np.add.reduceat(hidden * probability[:, None], starts, axis=0)
    n_positive = np.add.reduceat(target, starts)
    positive = target > 0
    inverse = np.repeat(1.0 / n_positive.clip(min=1), counts)[positive]
    group = np.repeat(np.arange(len(counts)), counts)[positive]
    return expectation[group] - hidden[positive], inverse


@torch.inference_mode()
def production(model, subset, selected, bounds, offsets):
    snapshot = []
    hook = model.head[-1].register_forward_pre_hook(lambda _, args: snapshot.append(args[0]))
    gradients, weights, strata = [], [], []
    try:
        for i in range(0, len(selected), BATCH):
            batch = collate_feeds([subset[int(j)] for j in selected[i:i+BATCH]])
            logit = model(batch)
            hidden = snapshot.pop()
            valid = ~batch["candidate_padding"]
            position = batch["position"]
            bucket = torch.bucketize(position, bounds)
            logit = logit + offsets[bucket]
            target = batch["target"][valid].numpy()
            gradient, weight = positive_gradients(hidden[valid].numpy(), logit[valid].numpy(), target, valid.sum(1).numpy())
            distance = (position.masked_fill(~valid, -1).max(1).values[:, None] - position).clamp(max=4)
            group = (batch["candidate_category"] * 100 + bucket * 5 + distance)[valid].numpy()[target > 0]
            gradients.append(gradient)
            weights.append(weight)
            strata.append(group)
    finally:
        hook.remove()
    return tuple(np.concatenate(values) for values in (gradients, weights, strata))


def reweight(gradients, strata, direction, rng):
    alignment = gradients @ direction
    order = np.argsort(strata, kind="stable")
    cuts = np.flatnonzero(np.diff(strata[order])) + 1
    actual = np.ones(len(gradients), dtype=np.float32)
    shuffled = actual.copy()
    for rows in np.split(order, cuts):
        if len(rows) >= 16:
            relative = (rankdata(alignment[rows]) - 0.5) / len(rows)
            actual[rows] = 0.5 + relative
            shuffled[rows] = actual[rng.permutation(rows)]
    return actual, shuffled


def run(output, threads):
    torch.set_num_threads(threads)
    rng = np.random.default_rng(SEED)
    state = torch.load(ANCHOR, map_location="cpu", weights_only=True)
    model = HistoryRanker(**state["model_params"])
    model.load_state_dict(state["state_dict"], strict=True)
    model.eval()
    manifest = json.loads((R02 / "seed-666/run.json").read_text())["pretraining"]
    bounds, offsets = (torch.tensor(manifest[key]) for key in ("position_upper_bounds", "position_bias"))
    raw = [p for p in sorted((PROD / "impressions").glob("*.parquet")) if (FEATURES / "train" / p.name).is_file()]
    parts = [raw[i] for i in np.linspace(0, len(raw)-1, 8, dtype=int)]
    if len(set(parts)) != 8:
        raise ValueError("Expected eight matched production shards")
    gathered = []
    for part in parts:
        subset = data(PROD, FEATURES / "train" / part.name, state, files=[part])
        indices = rng.choice(len(subset), size=1024, replace=False)
        records = production(model, subset, indices, bounds, offsets)
        gathered.append(records)
        print(json.dumps({"production_parts": len(gathered), "last_positives": len(records[0])}), flush=True)
    p_grad, importance, strata = (np.concatenate(values) for values in zip(*gathered))

    randomized = data(VAL, FEATURES / "val", state)
    logit, hidden, context = representations(model, randomized, BATCH)
    del context
    ts = randomized.feeds["timestamp"].to_numpy()
    counts = np.diff(randomized.offsets)
    target = randomized.targets.numpy().astype(np.int8)
    fit, tune, late = ts <= FIT_END, (ts > FIT_END) & (ts <= TUNE_END), ts > TUNE_END
    fit_rows = np.repeat(fit, counts)

    def random_grad(mask):
        selected = np.repeat(mask, counts)
        gradient, weight = positive_gradients(hidden[selected], logit[selected], target[selected], counts[mask])
        return np.average(gradient, axis=0, weights=weight).astype(np.float32)

    direction = random_grad(fit)
    variable, shuffled = reweight(p_grad, strata, direction, rng)
    uniform = np.average(p_grad, axis=0, weights=importance).astype(np.float32)
    unit_production = uniform / np.linalg.norm(uniform)
    angle_direction = direction - (direction @ unit_production) * unit_production
    angular, angular_shuffle = reweight(p_grad, strata, angle_direction, rng)
    candidates = {"uniform": uniform, "fit_gradient": direction}
    for name, scale in (("aligned", variable), ("shuffled", shuffled), ("angular", angular), ("angular_shuffle", angular_shuffle)):
        candidates[name] = np.average(p_grad, axis=0, weights=importance * scale).astype(np.float32)

    frame = randomized.keys.with_columns(pl.Series("target", target)).filter(~fit_rows)
    indices = frame.with_row_index("seq").sort(KEYS)["seq"].to_numpy()
    frame = frame[indices]
    actual_logit, actual_hidden = logit[~fit_rows][indices], hidden[~fit_rows][indices]
    starts, _, mean, original = ranked(frame, False)
    feed, item, labels = (frame[name].to_numpy() for name in (*KEYS, "target"))
    held = randomized.feeds.filter(~fit).sort("feed_id")
    np.testing.assert_array_equal(feed[starts], held["feed_id"])
    archive = pl.read_parquet(R02 / "ensemble-validation.parquet").sort(KEYS)
    np.testing.assert_array_equal(original, archive["score"])
    base = ordinal(feed, item, actual_logit)
    scores = {"r02": original, "frozen": base}
    for name, vector in candidates.items():
        rank = ordinal(feed, item, actual_logit - actual_hidden @ (STEP_NORM * vector / np.linalg.norm(vector)))
        scores[name] = rank
        scores[f"{name}_blend25"] = ordinal(feed, item, 0.75 * mean + 0.25 * rank)
    values = {name: per_feed_ndcg(feed, labels, score)[1] for name, score in scores.items()}
    users = held["user_id"].to_numpy()
    units = np.where(users > 0, users, -feed[starts].astype(np.int64) - 1)
    by_time = held["timestamp"].to_numpy() <= TUNE_END
    split = {}
    diagnostics = {}
    for name, flag, mask in (("tuning", by_time, tune), ("late", ~by_time, late)):
        actual_gradient = random_grad(mask)
        diagnostics[name] = {key: float(value @ actual_gradient / (np.linalg.norm(value) * np.linalg.norm(actual_gradient))) for key, value in candidates.items()}
        comparisons = [("aligned_blend25", v) for v in ("uniform_blend25", "shuffled_blend25", "r02", "fit_gradient_blend25")]
        comparisons.extend(("aligned", key) for key in ("uniform", "shuffled", "frozen"))
        comparisons.extend(("angular_blend25", key) for key in ("uniform_blend25", "angular_shuffle_blend25", "r02", "fit_gradient_blend25"))
        split[name] = {
            "ndcg": {key: float(value[flag].mean()) for key, value in values.items()},
            "comparisons": {f"{a}_vs_{b}": paired_statistics((values[a] - values[b])[flag], units[flag]) for a,b in comparisons},
        }
    result = {"production_parts": [path.name for path in parts], "production_positives": len(importance), "source_feeds": 8192,
              "changed_positives": int((variable != 1).sum()), "angular_changed_positives": int((angular != 1).sum()),
              "follow_up_randomized_feeds": int(fit.sum()),
              "gradient_cosines": diagnostics, "results": split}
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--threads", type=int, default=6)
    args = cli.parse_args()
    run(args.output, args.threads)

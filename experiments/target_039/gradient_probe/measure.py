"""Measure local agreement of production and randomized ListNet gradients."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from neural_data import FeedData, collate_feeds
from neural_model import HistoryRanker, ranking_loss

R02 = Path("/tmp/avito-fulltrain/results/train-r02/seed-666")
VAL = Path("/tmp/avito-model-plan/real_val")
PROD = Path("/tmp/avito-ml-cup-2026/neural-raw/train")
FEATURES = Path("/tmp/avito-ml-cup-2026/prep-r01-output/features")
FIT_END = 1790110848
BATCH = 16


def data(root, features, state, files=None):
    feed = FeedData(
        root, features=features, feature_names=state["feature_names"],
        prior_table=ROOT / "solution/item_priors.parquet",
        history_limit=state["model_params"]["history_limit"], files=files,
    )
    feed.set_normalization(state["normalization"])
    return feed


def collect(model, feed_data, rows, buckets=None, offsets=None):
    params = list(model.parameters())
    output = []
    losses = []
    for start in range(0, len(rows), BATCH):
        keys = rows[start:start + BATCH]
        batch = collate_feeds([feed_data[i] for i in keys])
        logit = model(batch)
        if buckets is not None:
            logit = logit + offsets[torch.bucketize(batch["position"].contiguous(), buckets)]
        loss = ranking_loss(logit, batch["target"], batch["candidate_padding"], kind="listnet")
        grad = torch.autograd.grad(loss, params)
        flat = torch.cat([value.flatten() for value in grad]).numpy()
        output.append(flat)
        losses.append(loss.item())
    return output, losses


def cosine(q, p, r):
    num = np.einsum("...i,ij,...j->...", p, q, r)
    norm_p = np.einsum("...i,ij,...j->...", p, q, p)
    norm_r = np.einsum("...i,ij,...j->...", r, q, r)
    return num / np.sqrt(norm_p * norm_r)


def summaries(matrix, blocks, parameter_slices):
    rng = np.random.default_rng(666)
    left = np.zeros(2 * blocks)
    left[:blocks] = 1 / blocks
    right = np.roll(left, blocks)
    early = np.zeros_like(left)
    early[blocks:blocks + blocks // 2] = 2 / blocks
    late = 2 * right - early
    x = rng.multinomial(blocks, left, size=2000) / blocks
    y = rng.multinomial(blocks, right, size=2000) / blocks
    rows = {}
    for name, spans in parameter_slices.items():
        part = np.concatenate([matrix[:, i:j] for i, j in spans], axis=1)
        q = part.astype(np.float64) @ part.T
        q = (q + q.T) / 2
        intervals = np.quantile(cosine(q, x, y), [0.025, 0.975])
        rows[name] = {
            "cosine_production_randomized": float(cosine(q, left, right)),
            "cosine_randomized_halves": float(cosine(q, early, late)),
            "dot_production_randomized": float(left @ q @ right),
            "cosine_bootstrap": intervals.tolist(),
        }
    return rows


def main():
    torch.set_num_threads(5)
    rng = np.random.default_rng(666)
    state = torch.load(R02 / "pretrained.pt", map_location="cpu", weights_only=True)
    model = HistoryRanker(**state["model_params"]).eval()
    model.load_state_dict(state["state_dict"])
    previous = json.loads((R02 / "run.json").read_text())["pretraining"]
    buckets = torch.tensor(previous["position_upper_bounds"])
    offsets = torch.tensor(previous["position_bias"])
    avail = [
        p for p in sorted((PROD / "impressions").glob("*.parquet"))
        if (FEATURES / "train" / p.name).is_file()
    ]
    selected = [avail[i] for i in np.linspace(0, len(avail) - 1, 4, dtype=int)]
    if len(set(selected)) != 4:
        raise ValueError("Expected at least four available production shards with aligned features")
    production = []
    prod_losses = []
    for path in selected:
        subset = data(PROD, FEATURES / "train" / path.name, state, files=[path])
        rows = rng.choice(len(subset), 128, replace=False)
        grad, loss = collect(model, subset, rows, buckets, offsets)
        production.extend(grad)
        prod_losses.extend(loss)
        print(json.dumps({"production_blocks": len(production)}), flush=True)
    randomized = data(VAL, FEATURES / "val", state)
    eligible = np.flatnonzero(randomized.feeds["timestamp"].to_numpy() <= FIT_END)
    rows = rng.choice(eligible, 512, replace=False)
    grads, losses = collect(model, randomized, rows)
    matrix = np.stack([*production, *grads])
    parameter_slices = {"model": [(0, matrix.shape[1])]}
    current = 0
    for name, parameter in model.named_parameters():
        count = parameter.numel()
        root = name.split(".")[0]
        parameter_slices.setdefault(root, []).append((current, current + count))
        current += count
    result = {
        "production_parts": [p.name for p in selected],
        "batch_size": BATCH,
        "feeds_per_domain": len(rows),
        "production_loss": float(np.mean(prod_losses)),
        "randomized_loss": float(np.mean(losses)),
        "gradients": summaries(matrix, len(production), parameter_slices),
    }
    (HERE / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["gradients"]), flush=True)


if __name__ == "__main__":
    main()

"""Predict historical item-to-context assignment after matching cosine similarity."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.target_039.retrieval.measure import (
    AGE_WEIGHT, HISTORY, TRAIN, VAL, item_vectors, load_vectors, padded, unit,
)

SEED = 666
TRAIN_SHARDS = (2, 21, 79, 99, 118, 126, 188, 191, 194, 222, 256, 306, 455, 496, 509, 510)
ANCHORS = (0, 4, 8, 12)
HISTORY_SIZE = max(ANCHORS) + 9
FIT_END_DAY = 1789516800 // 86400
HOLD_START_DAY = 1789689600 // 86400
MAX_COSINE_GAP = 0.05
DONOR_DRAWS = 64
EPOCHS = 5
BATCH = 1024
LATENT_COMPONENTS = 16


def contexts(path):
    files = sorted(p for p in (path / "impressions").glob("part-*.parquet")
                   if int(p.name.split("-")[1]) in TRAIN_SHARDS)
    if tuple(int(p.name.split("-")[1]) for p in files) != TRAIN_SHARDS:
        raise ValueError("The 16 fixed production shards are required for this comparison")
    raw = (
        pl.scan_parquet(files)
        .select("feed_id", "user_id", "timestamp", *[pl.col(k).list.head(HISTORY_SIZE) for k in HISTORY])
        .filter(pl.col("user_id") > 0)
        .sort("timestamp", "feed_id")
        .unique("user_id", keep="first", maintain_order=True)
        .collect()
    )
    item_memory = load_vectors(path)
    result = []
    for chunk in raw.iter_slices(1024):
        ids, indices, categories = (padded(chunk, name, HISTORY_SIZE) for name in HISTORY)
        vectors = item_vectors(indices, ids, item_memory)
        valid = np.any(vectors != 0, axis=-1)
        for at in ANCHORS:
            earlier = slice(at + 1, at + 9)
            keep = (valid[:, at] & (valid[:, earlier].sum(axis=1) >= 2)
                    & (categories[:, at] > 0) & ~np.any(ids[:, earlier] == ids[:, [at]], axis=1))
            pooled = unit(np.sum(vectors[keep, earlier] * AGE_WEIGHT[None, :, None], axis=1))
            result.append((
                pooled, vectors[keep, at], ids[keep, at], ids[keep, earlier],
                categories[keep, at], chunk["user_id"].to_numpy()[keep],
                chunk["timestamp"].to_numpy()[keep] // 86400,
            ))
    packed = [np.concatenate(part) for part in zip(*result, strict=True)]
    return dict(zip(("context", "item", "item_id", "older_id", "category", "user", "day"), packed, strict=True))


def match(examples, indices, rng):
    x, y = examples["context"], examples["item"]
    user, ids, past = (examples[k] for k in ("user", "item_id", "older_id"))
    own = np.einsum("nd,nd->n", x, y)
    strata = examples["day"] * 128 + examples["category"]
    groups = indices[np.argsort(strata[indices], kind="stable")]
    breaks = np.flatnonzero(np.diff(strata[groups])) + 1
    blocks = []
    for group in np.split(groups, breaks):
        if len(group) < 2:
            continue
        for start in range(0, len(group), 512):
            a = group[start:start + 512]
            b = rng.choice(group, size=(len(a), DONOR_DRAWS))
            left_gap = np.abs(own[a, None] - np.einsum("nd,nkd->nk", x[a], y[b]))
            right_gap = np.abs(own[b] - np.einsum("nkd,nd->nk", x[b], y[a]))
            blocked = (user[a, None] == user[b]) | (ids[a, None] == ids[b])
            blocked |= (ids[b][..., None] == past[a, None, :]).any(axis=-1)
            blocked |= (ids[a, None, None] == past[b]).any(axis=-1)
            distance = np.where(blocked, np.inf, np.maximum(left_gap, right_gap))
            chosen = distance.argmin(axis=1)
            use = distance[np.arange(len(a)), chosen] <= MAX_COSINE_GAP
            blocks.append(np.column_stack((a[use], b[np.arange(len(a)), chosen][use])))
    if not blocks:
        raise ValueError("No candidate pairs were matched")
    pairs = np.unique(np.sort(np.concatenate(blocks), axis=1), axis=0)
    if not len(pairs):
        raise ValueError("No pair satisfies the symmetric cosine threshold")
    left, right = pairs.T
    one = own[left] - np.einsum("nd,nd->n", x[left], y[right])
    two = own[right] - np.einsum("nd,nd->n", x[right], y[left])
    if max(np.abs(one).max(), np.abs(two).max()) > MAX_COSINE_GAP + 1e-6:
        raise ValueError("Cosine balance failed after matching")
    return pairs, np.column_stack([one, two])


class AssignmentScore(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(512, 96), nn.LayerNorm(96), nn.GELU())
        self.residual = nn.Linear(96, 1)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    def encode(self, context, item):
        features = torch.cat((context, item, context * item, torch.abs(context - item)), dim=-1)
        return self.encoder(8 * features)

    def forward(self, context, item):
        return 8 * (context * item).sum(dim=-1) + self.residual(self.encode(context, item)).squeeze(-1)


def assignment_margin(model, context, item, pairs):
    a, b = pairs.T
    left, right = context[a], context[b]
    first, second = item[a], item[b]
    return model(left, first) + model(right, second) - model(left, second) - model(right, first)


def train(examples, train_pairs, held_pairs, held_cosine):
    x, y = torch.from_numpy(examples["context"]), torch.from_numpy(examples["item"])
    rng = np.random.default_rng(SEED)
    order = [rng.permutation(len(train_pairs)) for _ in range(EPOCHS)]
    shuffled = torch.from_numpy(rng.integers(0, 2, size=len(train_pairs)).astype(np.float32))
    models, reports = {}, {}
    for name in ("real", "shuffled"):
        torch.manual_seed(SEED)
        model = AssignmentScore()
        labels = torch.ones_like(shuffled) if name == "real" else shuffled
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
        losses = []
        for epoch in order:
            total = 0.0
            for start in range(0, len(epoch), BATCH):
                take = epoch[start:start + BATCH]
                margin = assignment_margin(model, x, y, train_pairs[take])
                loss = F.binary_cross_entropy_with_logits(margin, labels[take])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total += float(loss.detach()) * len(take)
            losses.append(total / len(epoch))
        model.eval()
        with torch.inference_mode():
            margin = torch.cat([assignment_margin(model, x, y, b) for b in np.array_split(
                held_pairs, max(1, int(np.ceil(len(held_pairs) / BATCH)))
            )]).numpy()
        models[name] = model
        reports[name] = {"train_loss": losses, **quality(margin)}
        print(json.dumps({"arm": name, **reports[name]}), flush=True)
    return models, {"cosine": quality(8 * held_cosine.sum(axis=1)), **reports}


def quality(margin):
    return {
        "accuracy": float(np.mean((margin > 0) + 0.5 * (margin == 0))),
        "logloss": float(np.mean(np.logaddexp(0, -margin))),
    }


def fit_projections(models, examples, pairs):
    rng = np.random.default_rng(SEED)
    probe = pairs[rng.choice(len(pairs), min(8192, len(pairs)), replace=False)]
    a, b = probe.T
    x = torch.from_numpy(examples["context"][np.r_[a, b, a, b]])
    y = torch.from_numpy(examples["item"][np.r_[a, b, b, a]])
    output = {}
    with torch.inference_mode():
        for name, model in models.items():
            hidden = torch.cat([model.encode(x[i:i + BATCH], y[i:i + BATCH])
                                for i in range(0, len(x), BATCH)]).numpy().astype(np.float64)
            mean = hidden.mean(axis=0)
            eigenvalues, eigenvectors = np.linalg.eigh(np.cov(hidden, rowvar=False))
            axes = eigenvectors[:, -LATENT_COMPONENTS:]
            output[name] = (mean.astype(np.float32), axes.astype(np.float32),
                            float(eigenvalues[-LATENT_COMPONENTS:].sum() / eigenvalues.sum()))
    return output


def randomized_scores(path, models, source_max_day, projections):
    raw = (
        pl.scan_parquet(sorted((path / "impressions").glob("*.parquet")))
        .select("feed_id", "timestamp", "item_id", "item_id__embedding_idx",
                *[pl.col(k).list.head(8) for k in HISTORY])
        .sort("feed_id").collect()
    )
    if len(raw) != 14423 or raw["timestamp"].min() // 86400 <= source_max_day:
        raise ValueError("Expected all later randomized feeds")
    item_memory = load_vectors(path)
    results = []
    with torch.inference_mode():
        for chunk in raw.iter_slices(128):
            ids, index = (padded(chunk, name, 8) for name in HISTORY[:2])
            past = item_vectors(index, ids, item_memory)
            pooled = unit((past * AGE_WEIGHT[None, :, None]).sum(axis=1))
            rows = chunk.select("feed_id", "item_id", "item_id__embedding_idx").explode("item_id", "item_id__embedding_idx")
            counts = chunk["item_id"].list.len().to_numpy()
            context = np.repeat(pooled, counts, axis=0)
            candidate = item_vectors(rows["item_id__embedding_idx"], rows["item_id"], item_memory)
            valid = np.any(context != 0, axis=1) & np.any(candidate != 0, axis=1)
            cosine = np.einsum("nd,nd->n", context, candidate)
            x, y = torch.from_numpy(context), torch.from_numpy(candidate)
            values = []
            for name, model in models.items():
                hidden = model.encode(x, y)
                value = 8 * cosine + model.residual(hidden).squeeze(-1).numpy()
                values.append(pl.Series(name, np.where(valid, value, 0)))
                if name in projections:
                    mean, axes, _ = projections[name]
                    latent = (hidden.numpy() - mean) @ axes
                    latent[~valid] = 0
                    values.extend(pl.Series(f"{name}_latent_{i}", part) for i, part in enumerate(latent.T))
            results.append(rows.select("feed_id", "item_id").with_columns(
                pl.Series("cosine", cosine), pl.Series("history_available", valid), *values))
    return pl.concat(results).sort("feed_id", "item_id")


def run(args):
    torch.set_num_threads(args.threads)
    examples = contexts(TRAIN)
    held = np.flatnonzero(examples["day"] >= HOLD_START_DAY)
    earlier = (examples["day"] < FIT_END_DAY) & ~np.isin(examples["item_id"], examples["item_id"][held])
    fit = np.flatnonzero(earlier)
    if np.intersect1d(examples["user"][fit], examples["user"][held]).size:
        raise ValueError("Production user split is not disjoint")
    rng = np.random.default_rng(SEED)
    train_pairs, train_cosine = match(examples, fit, rng)
    held_pairs, held_cosine = match(examples, held, rng)
    report = {
        "extracted_examples": len(examples["user"]), "fit_eligible": len(fit), "held_eligible": len(held),
        "fit_pairs": len(train_pairs), "held_pairs": len(held_pairs),
        "median_abs_cosine_gap": {"fit": float(np.median(np.abs(train_cosine))),
                                  "held": float(np.median(np.abs(held_cosine)))},
        "matched_max_cosine_gap": MAX_COSINE_GAP, "donor_draws": DONOR_DRAWS,
        "train_before_utc_day": FIT_END_DAY, "hold_from_utc_day": HOLD_START_DAY,
        "train_held_target_ids_disjoint": True, "train_held_users_disjoint": True,
    }
    print(json.dumps(report), flush=True)
    models, scores = train(examples, train_pairs, held_pairs, held_cosine)
    report["held_assignment"] = scores
    projections = fit_projections(models, examples, train_pairs) if args.latent else {}
    args.output.mkdir(parents=True, exist_ok=False)
    predictions = randomized_scores(VAL, models, int(examples["day"].max()), projections)
    predictions.write_parquet(args.output / "features.parquet")
    report["randomized_candidates"] = len(predictions)
    report["history_available"] = float(predictions["history_available"].mean())
    report["retained_latent_variance_fraction"] = {name: var for name, (_, _, var) in projections.items()}
    (args.output / "assignment.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--latent", action="store_true", help="Export 16 production-fitted latent components per teacher")
    run(parser.parse_args())

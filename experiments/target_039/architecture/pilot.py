"""Test an item-conditioned history kernel on top of fixed production logits."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from data import R02, ROOT, load_val, teacher_scores

sys.path.insert(0, str(ROOT / "experiments/neural_fulltrain_20261117"))
from compare import checked_scores, ordinal, paired_bootstrap, per_feed_ndcg
from neural_data import collate_feeds
from neural_model import ranking_loss
from neural_train import FIT_END, TUNE_END

HISTORY_LIMIT = 96
N_HEADS = 4
HEAD_WIDTH = 8
N_MEMORY = N_HEADS * 8
R02_SCORES = Path("/tmp/avito-fulltrain/results/train-r02")


class HistoryKernel(nn.Module):
    """Learn relative affinities to individual events and pool across history windows."""

    def __init__(self, feature_count, with_history):
        super().__init__()
        self.with_history = with_history
        self.query = nn.Linear(128, N_HEADS * HEAD_WIDTH, bias=False)
        self.key = nn.Linear(128, N_HEADS * HEAD_WIDTH, bias=False)
        self.key.load_state_dict(self.query.state_dict())
        self.event_type = nn.Embedding(128, N_HEADS, padding_idx=0)
        self.event_source = nn.Embedding(128, N_HEADS, padding_idx=0)
        self.same_category = nn.Parameter(torch.zeros(N_HEADS))
        nn.init.zeros_(self.event_type.weight)
        nn.init.zeros_(self.event_source.weight)
        self.head = nn.Sequential(
            nn.Linear(feature_count + 33 + N_MEMORY, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(96, 1),
        )
        self.candidate_vector = nn.Linear(128, 32, bias=False)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def heads(self, projection, vectors):
        shape = (*vectors.shape[:-1], N_HEADS, HEAD_WIDTH)
        return F.normalize(projection(vectors).reshape(shape), dim=-1).transpose(1, 2)

    @staticmethod
    def pool(edges, mask):
        maximum = edges.masked_fill(~mask, -8).amax(-1)
        average = (
            ((edges.exp() * mask).sum(-1) / mask.sum(-1).clamp_min(1))
            .clamp_min(1e-4)
            .log()
        )
        valid = mask.any(-1)
        return maximum.masked_fill(~valid, 0), average.masked_fill(~valid, 0)

    def memory(self, candidate, batch):
        length = batch["history_embeddings"].shape[1]
        if not self.with_history or length == 0:
            return candidate.new_zeros((*candidate.shape[:-1], N_MEMORY))
        history_raw = batch["history_embeddings"]
        history = F.normalize(history_raw, dim=-1)
        q, k = self.heads(self.query, candidate), self.heads(self.key, history)
        affinity = q @ k.transpose(-1, -2)
        cosine = (candidate @ history.transpose(-1, -2)).unsqueeze(1)
        type_bias = self.event_type(batch["history_type"])
        source_bias = self.event_source(batch["history_source"])
        history_bias = type_bias.add(source_bias).transpose(1, 2).unsqueeze(2)
        candidate_cat = batch["candidate_category"].unsqueeze(-1)
        same = (candidate_cat == batch["history_category"].unsqueeze(1)) & (
            candidate_cat != 0
        )
        edge_score = (
            2 * affinity
            + 2 * cosine
            + history_bias
            + same.unsqueeze(1) * self.same_category[None, :, None, None]
        ).clamp(-8, 8)
        valid = (~batch["history_padding"] & history_raw.ne(0).any(dim=-1))[
            :, None, None
        ]
        summaries = []
        # Three chronological windows, plus one category-specific pool over all recent events.
        for start, stop in ((0, 8), (8, 32), (32, HISTORY_LIMIT)):
            end = min(stop, length)
            if end <= start:
                summaries.extend([edge_score.new_zeros(edge_score.shape[:3])] * 2)
            else:
                summaries.extend(
                    self.pool(edge_score[..., start:end], valid[..., start:end])
                )
        summaries.extend(self.pool(edge_score, valid & same.unsqueeze(1)))
        return torch.cat(summaries, dim=1).transpose(1, 2)

    def forward(self, batch, base):
        candidate = F.normalize(batch["candidate_embeddings"], dim=-1)
        user = F.normalize(batch["user_embedding"], dim=-1).unsqueeze(1)
        features = torch.cat(
            (
                batch["candidate_features"],
                base.clamp(-8, 8).unsqueeze(-1),
                self.candidate_vector((candidate + candidate * user) * 8),
                self.memory(candidate, batch),
            ),
            dim=-1,
        )
        return base + self.head(features).squeeze(-1)


class RowData(Dataset):
    def __init__(self, data, base):
        self.data = data
        self.base = base

    def __getitem__(self, index):
        feed = self.data[index]
        for name in ("embeddings", "category", "type", "source"):
            key = f"history_{name}"
            feed[key] = feed[key][:HISTORY_LIMIT]
        feed["base"] = self.base[
            self.data.offsets[index] : self.data.offsets[index + 1]
        ]
        return feed

    def batches(self, indices, batch_size):
        for batch in np.array_split(
            indices, (len(indices) + batch_size - 1) // batch_size
        ):
            inputs = collate_feeds([self[index] for index in batch])
            yield batch, inputs.pop("base"), inputs


def ordered_batches(data, indices, batch_size, rng=None):
    candidates = np.diff(data.offsets)[indices]
    history = np.minimum(np.diff(data.history_offsets)[indices], HISTORY_LIMIT)
    order = indices[np.lexsort((candidates, history // 16))]
    buckets = np.array_split(
        order, (len(order) + 8 * batch_size - 1) // (8 * batch_size)
    )
    if rng is None:
        return buckets
    rng.shuffle(buckets)
    return [rng.permutation(bucket) for bucket in buckets]


def train(model, rows, fit, batch_size, optimizer, rng):
    model.train()
    mean_loss = []
    for bucket in ordered_batches(rows.data, fit, batch_size, rng):
        for _, base, inputs in rows.batches(bucket, batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = ranking_loss(
                model(inputs, base),
                inputs["target"],
                inputs["candidate_padding"],
                kind="listnet",
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            mean_loss.append(float(loss.detach()))
    return float(np.mean(mean_loss))


@torch.inference_mode()
def score(model, rows, indices, batch_size):
    model.eval()
    scores = np.full(len(rows.data.keys), np.nan, dtype=np.float32)
    for bucket in ordered_batches(rows.data, indices, batch_size):
        for batch, base, inputs in rows.batches(bucket, batch_size):
            offsets = rows.data.offsets
            flat = np.concatenate(
                [np.arange(offsets[i], offsets[i + 1]) for i in batch]
            )
            scores[flat] = model(inputs, base)[~inputs["candidate_padding"]].numpy()
    return scores[np.isfinite(scores)]


def reference(data, indices):
    feeds = data.feeds[indices].sort("feed_id")
    offsets = data.offsets
    offsets = np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in indices])
    keys = (
        data.keys[offsets].with_row_index("correspondence").sort("feed_id", "item_id")
    )
    candidate_rows = offsets[keys["correspondence"].to_numpy()]
    candidate_labels = data.targets.numpy()[candidate_rows].astype(np.int8)
    ref = checked_scores(R02 / "ensemble-validation.parquet", labels=True)
    ref = ref.join(
        feeds.select(pl.col("feed_id").cast(pl.Int64)), on="feed_id", how="semi"
    )
    if not keys.select(pl.col("feed_id", "item_id").cast(pl.Int64)).equals(
        ref.select("feed_id", "item_id")
    ):
        raise ValueError("Official validation keys are misaligned")
    np.testing.assert_array_equal(candidate_labels, ref["target"].to_numpy())
    ensemble = []
    for seed in (666, 42, 2026):
        model = checked_scores(
            R02_SCORES / f"seed-{seed}" / "validation_predictions.parquet", labels=True
        )
        model = model.join(
            feeds.select(pl.col("feed_id").cast(pl.Int64)), on="feed_id", how="semi"
        )
        if not model.select("feed_id", "item_id").equals(
            ref.select("feed_id", "item_id")
        ):
            raise ValueError("Per-seed predictions are misaligned")
        ensemble.append(ordinal(ref["feed_id"], ref["item_id"], model["score"]))
    users = feeds["user_id"].to_numpy()
    indices = keys["correspondence"].to_numpy()
    return (
        keys["feed_id"].to_numpy(),
        keys["item_id"].to_numpy(),
        candidate_labels,
        np.where(users > 0, users, -1 - feeds["feed_id"].to_numpy()),
        indices,
        ref["score"].to_numpy(),
        np.sum(ensemble, axis=0),
    )


def evaluate(predicted, prior):
    feed, item, target, _, order, r02, rank_sum = prior
    single = ordinal(feed, item, predicted[order])
    merged = ordinal(feed, item, rank_sum + single)
    return {
        name: per_feed_ndcg(feed, target, scores)[1]
        for name, scores in (("r02", r02), ("single", single), ("blend25", merged))
    }


def fit_arm(rows, splits, references, args, with_history):
    fit, tune, late = splits
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = HistoryKernel(len(rows.data.feature_names), with_history)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    best, curve = None, []
    for epoch in range(0, args.epochs + 1):
        loss = train(model, rows, fit, args.batch, optimizer, rng) if epoch else None
        tune_scores = score(model, rows, tune, args.batch)
        metric = evaluate(tune_scores, references[0])
        entry = {
            "epoch": epoch,
            "loss": loss,
            "ndcg_tuning": {k: float(v.mean()) for k, v in metric.items()},
        }
        print(json.dumps({"with_history": with_history, **entry}), flush=True)
        curve.append(entry)
        if best is None or entry["ndcg_tuning"]["blend25"] > best[0]:
            best = (
                entry["ndcg_tuning"]["blend25"],
                epoch,
                {k: v.detach().clone() for k, v in model.state_dict().items()},
            )
    model.load_state_dict(best[2])
    scores = {
        name: evaluate(score(model, rows, ix, args.batch), prior)
        for name, ix, prior in zip(("tuning", "late"), (tune, late), references)
    }
    path = args.cache / ("history-head.pt" if with_history else "candidate-control.pt")
    torch.save({"with_history": with_history, "state_dict": best[2]}, path)
    return {"selected_epoch": best[1], "curve": curve}, scores


def run(args):
    start = time.monotonic()
    torch.set_num_threads(args.threads)
    data, checkpoint = load_val()
    rows = RowData(data, teacher_scores(data, checkpoint, args.cache, 16, "cpu"))
    timestamps = data.feeds["timestamp"].to_numpy()
    splits = tuple(
        np.flatnonzero(mask)
        for mask in (
            timestamps <= FIT_END,
            (timestamps > FIT_END) & (timestamps <= TUNE_END),
            timestamps > TUNE_END,
        )
    )
    if tuple(len(ix) for ix in splits) != (7543, 2069, 4811):
        raise ValueError("Unexpected evaluation slices")
    references = [reference(data, ix) for ix in splits[1:]]
    control_run, control = fit_arm(rows, splits, references, args, False)
    proposed_run, proposed = fit_arm(rows, splits, references, args, True)
    stats = {}
    for name, prior in zip(("tuning", "late"), references):
        users = prior[3]
        stats[name] = {
            "r02": float(proposed[name]["r02"].mean()),
            "proposed_single": float(proposed[name]["single"].mean()),
            "control_single": float(control[name]["single"].mean()),
            "proposed_blend25": float(proposed[name]["blend25"].mean()),
            "control_blend25": float(control[name]["blend25"].mean()),
            "proposed_vs_r02": paired_bootstrap(
                proposed[name]["blend25"] - proposed[name]["r02"], users
            ),
            "proposed_vs_control": paired_bootstrap(
                proposed[name]["blend25"] - control[name]["blend25"], users
            ),
        }
    return {
        "seed": args.seed,
        "elapsed_seconds": time.monotonic() - start,
        "control": control_run,
        "proposed": proposed_run,
        "metrics": stats,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("results.json")
    )
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2) + "\n")

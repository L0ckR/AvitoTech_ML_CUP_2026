"""Train paired contextual rankers on complete, labelled Avito validation feeds."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn

from evaluate import ranking_metrics
from .objective import click_loss, distill_loss, sample_view


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT / "research/feature_discovery_20261117/screening_features.parquet"
FEATURES = (
    "history_category_unique_share", "history_category_recent_shift", "history_category_type_entropy",
    "history_source0_recent_share", "history_source1_recent_share", "history_source2_recent_share",
    "history_type1_recent_share", "history_type2_recent_share", "history_type3_recent_share",
    "history_item_revisit_gap", "embedding_history_trend", "embedding_history_unique_max",
    "graph_item_recent_cooc", "graph_category_transition_lift", "graph_category_secondorder_lift",
    "existing_embedding_dot",
)


class FeedData:
    def __init__(self, path):
        cols = ["feed_id", "item_id", "timestamp", "user_id", "tuning", "score", "target", "category_id"]
        table = pl.read_parquet(path, columns=[*cols, *FEATURES]).sort("feed_id", "item_id")
        keys = table.select("feed_id", "item_id")
        if keys.n_unique() != table.height:
            raise ValueError("Candidate coordinates are not unique")
        ids = table["feed_id"].to_numpy()
        self.starts = np.r_[0, np.flatnonzero(np.diff(ids)) + 1]
        self.sizes = np.diff(np.r_[self.starts, len(ids)])
        self.feed = ids[self.starts]
        tuning = table["tuning"].to_numpy()[self.starts]
        self.users = table["user_id"].to_numpy()[self.starts]
        times = table["timestamp"].to_numpy()[self.starts]
        self.late = np.flatnonzero(~tuning)
        exclude = self.users[self.late][self.users[self.late] > 0]
        self.fit = np.flatnonzero(tuning & ~np.isin(self.users, exclude))
        if times[self.fit].max() >= times[self.late].min():
            raise ValueError("Expected strict chronology")
        self.anchor = table["score"].to_numpy().astype("f4")
        x = table.select(FEATURES).to_numpy().astype("f4")
        fit_x = x[np.repeat(np.isin(np.arange(len(self.starts)), self.fit), self.sizes)]
        x = ((x - fit_x.mean(0, dtype="f8")) / fit_x.std(0, dtype="f8").clip(1e-6)).clip(-8, 8)
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite source features")
        self.x = torch.from_numpy(np.ascontiguousarray(x, dtype="f4"))
        self.categories = torch.from_numpy(table["category_id"].to_numpy().astype("int64"))
        self.y = torch.from_numpy(table["target"].to_numpy().astype("f4"))

    def batches(self, indices, epoch, shuffle):
        # Keep padding bounded, and visit each feed exactly once per pass.
        rng = np.random.default_rng(4100 + epoch)
        group = self.sizes[indices] // 32
        batches = []
        for bucket in np.unique(group):
            members = indices[group == bucket]
            if shuffle:
                members = rng.permutation(members)
            batches.extend(members[i:i + 32] for i in range(0, len(members), 32))
        if shuffle:
            rng.shuffle(batches)
        for rows in batches:
            slots = np.arange(self.sizes[rows].max())[None]
            valid = slots < self.sizes[rows, None]
            pos = torch.from_numpy(np.where(valid, self.starts[rows, None] + slots, 0))
            yield rows, self.x[pos], self.categories[pos], self.y[pos], torch.from_numpy(valid)


class SetRanker(nn.Module):
    def __init__(self, width, category_count):
        super().__init__()
        self.category = nn.Embedding(category_count, 8)
        self.encode = nn.Sequential(nn.Linear(len(FEATURES) + 8, width), nn.LayerNorm(width), nn.GELU())
        self.attention = nn.Linear(width, 1)
        self.readout = nn.Sequential(
            nn.Linear(3 * width + 1, width), nn.LayerNorm(width), nn.GELU(), nn.Linear(width, 1),
        )

    def forward(self, x, cats, view):
        h = self.encode(torch.cat([x, self.category(cats)], -1))
        weights = self.attention(h).squeeze(-1).masked_fill(~view, -torch.inf).softmax(1)
        context = torch.sum(weights[..., None] * h, dim=1, keepdim=True).expand_as(h)
        # Counts and the attention context are recomputed on this exact view.
        counts = h.new_zeros(len(cats), self.category.num_embeddings)
        counts.scatter_add_(1, cats, view.float())
        share = counts.gather(1, cats) / view.sum(1, keepdim=True)
        return self.readout(torch.cat([h, h * context, h - context, share[..., None]], -1)).squeeze(-1)


def train_model(data, width, seed, epochs, mode, teachers=()):
    torch.manual_seed(seed)
    model = SetRanker(width, 128)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    steps = 0
    for epoch in range(epochs):
        generator = torch.Generator().manual_seed(7000 + epoch)
        for _, x, cats, y, valid in data.batches(data.fit, epoch, True):
            loss = click_loss(model(x, cats, valid), y, valid)
            if teachers:
                view = sample_view(valid, generator)
                teacher_view = view if mode == "matched" else valid
                with torch.no_grad():
                    target = torch.stack([m(x, cats, teacher_view) for m in teachers]).mean(0)
                loss = (loss + distill_loss(model(x, cats, view), target, view)) / 2
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            steps += 1
        print(f"{mode} seed={seed} epoch={epoch+1} steps={steps}", flush=True)
    return model.eval(), steps


def standardize(scores):
    return (scores - np.mean(scores)) / max(np.std(scores), 1e-6)


def per_feed(y, score):
    # Float32 is the precision of submitted predictions. Ties put negatives first.
    ranked = y[np.lexsort((y, -score.astype("f4")))]
    discount = 1 / np.log2(2 + np.arange(len(y)))
    ideal = discount[:int(y.sum())].sum()
    return float(np.dot(ranked, discount) / ideal) if ideal else 1.0


@torch.no_grad()
def evaluate(data, models):
    result = {}
    checks = {name: [] for name in [*models, "anchor"]}
    consistency = []
    predictions = []
    generator = torch.Generator().manual_seed(16004)
    for rows, x, cats, y, valid in data.batches(data.late, 0, False):
        all_scores = {name: torch.stack([net(x, cats, valid) for net in nets]).mean(0)
                      for name, nets in models.items()}
        view = sample_view(valid, generator)
        cropped = torch.stack([net(x, cats, view) for net in models["teacher"]]).mean(0)
        a, b = (raw.masked_fill(~view, -torch.inf).softmax(1) for raw in (cropped, all_scores["teacher"]))
        consistency.extend((a - b).abs().sum(1).mul(0.5).tolist())
        for j, row in enumerate(rows):
            n = data.sizes[row]
            labels = y[j, :n].numpy()
            start = data.starts[row]
            anchor = data.anchor[start:start + n]
            values = {name: score[j, :n].numpy() for name, score in all_scores.items()}
            values["anchor"] = anchor
            for name, scores in values.items():
                checks[name].append(per_feed(labels, scores))
            for name in ("matched", "restricted"):
                scores = (7 * standardize(anchor) + standardize(values[name])) / 8
                result.setdefault("blend_" + name, []).append(per_feed(labels, scores))
            predictions.append((row, labels, values["matched"]))
    result.update(checks)
    result = {key: np.asarray(vals) for key, vals in result.items()}
    rows = np.array([r for r, _, _ in predictions])
    f = np.concatenate([np.full(len(y), data.feed[r]) for r, y, _ in predictions])
    y = np.concatenate([y for _, y, _ in predictions])
    scores = np.concatenate([s for _, _, s in predictions])
    verified = ranking_metrics(f, y, scores)["ndcg"]
    np.testing.assert_allclose(verified, result["matched"].mean(), atol=1e-12, rtol=0)
    uid = data.users[rows].astype("i8")
    uid = np.where(uid > 0, uid, -1 - data.feed[rows].astype("i8"))
    _, inverse = np.unique(uid, return_inverse=True)
    counts = np.bincount(inverse)
    comparisons = {}
    for name, base in (("matched", "restricted"), ("blend_matched", "blend_restricted"),
                       ("blend_matched", "anchor"), ("blend_restricted", "anchor")):
        diff = result[name] - result[base]
        sums = np.bincount(inverse, weights=diff)
        rng = np.random.default_rng(4411)
        draws = []
        for _ in range(40):
            idx = rng.integers(len(counts), size=(50, len(counts)))
            draws.extend(sums[idx].sum(1) / counts[idx].sum(1))
        comparisons[f"{name}_minus_{base}"] = {"delta": diff.mean(), "ci95": np.quantile(draws, [.025, .975]).tolist()}
    return {"ndcg": {k: float(v.mean()) for k, v in result.items()}, "paired": comparisons,
            "teacher_probability_total_variation_crop_vs_restriction": float(np.mean(consistency)),
            "late_clusters": len(counts), "late_candidates": len(y), "metric_crosscheck": verified}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if min(args.epochs, args.threads) < 1:
        parser.error("Epoch and thread counts must be positive")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    data = FeedData(args.source)
    models, steps = {}, {}
    for mode in ("teacher", "restricted", "matched"):
        models[mode] = []
        steps[mode] = []
        for seed in ((43, 107) if mode == "teacher" else (55, 199)):
            model, n = train_model(data, 64 if mode == "teacher" else 32, seed, args.epochs, mode,
                                   models["teacher"] if mode != "teacher" else ())
            models[mode].append(model)
            steps[mode].append(n)
    output = dict(epochs=args.epochs, torch=torch.__version__, polars=pl.__version__, numpy=np.__version__,
                  threads=args.threads, source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
                  model_source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                       for p in [HERE / "objective.py", Path(__file__), HERE / "protocol.md"]},
                  fit_feeds=len(data.fit), late_feeds=len(data.late), known_user_overlap=0,
                  steps_per_model=steps, **evaluate(data, models))
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps(output["paired"]), flush=True)


if __name__ == "__main__":
    main()

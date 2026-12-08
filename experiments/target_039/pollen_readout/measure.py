"""Compare Meta Pollen-inspired value aggregation with matched arithmetic pooling."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import polars as pl
import torch
from torch import nn

sys.path.insert(0, str(Path.cwd()))
from experiments.target_039.retrieval.measure import (
    FIT_END, R02, TUNE_END, VAL, load_scores, ordinal, paired_statistics, per_feed_ndcg,
)

PREPARED = Path("/tmp/avito-ml-cup-2026/prep-r01-output/features/val")
CONTEXT = Path("/tmp/avito-target039/learner-context/val")
KEYS = ("feed_id", "item_id")
NUMERIC = tuple(f"f{i}" for i in range(1, 6))
RELATIVE = tuple(f"f{i}_feed_{name}" for name in ("rank", "diff") for i in range(1, 6))
PROFILE = ("embedding_cosine", "history_cosine_max", "history_cosine_mean",
           "history_category_id_count", "history_category_id_recency")
HISTORY = ("history_8_max", "same_category_32_max", "history_ema_16",
           "history_128_mean", "slate_same_category_mean", "slate_cos_support_85")
SEED = 77931
N_TRAIN = 3072
BATCH = 48
EPOCHS = 2
WIDTH = 16
HEADS = 2
LAYERS = 2


def value_pool(weights, values, geometric):
    magnitude = values.abs() + 1e-6
    mean = (weights @ magnitude.log()).exp() if geometric else weights @ magnitude
    return mean * values.sign()


class FieldBlock(nn.Module):
    def __init__(self, geometric):
        super().__init__()
        self.geometric = geometric
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.mix = nn.Linear(WIDTH, WIDTH)
        self.norm_mix = nn.LayerNorm(WIDTH)
        self.norm_ff = nn.LayerNorm(WIDTH)
        self.ff = nn.Sequential(nn.Linear(WIDTH, 2*WIDTH), nn.GELU(), nn.Linear(2*WIDTH, WIDTH))

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = (p.reshape(b, t, HEADS, d // HEADS).transpose(1, 2) for p in self.qkv(x).chunk(3, -1))
        attn = ((q @ k.transpose(-1, -2)) / (d // HEADS)**0.5).softmax(dim=-1)
        attended = value_pool(attn, v, self.geometric).transpose(1, 2).reshape(b, t, d)
        x = self.norm_mix(x + x * self.mix(attended))
        return self.norm_ff(x + self.ff(x))


class FieldHead(nn.Module):
    def __init__(self, widths, geometric):
        super().__init__()
        self.widths = widths
        self.encoders = nn.ModuleList(nn.Linear(w, WIDTH) for w in widths)
        self.category = nn.Embedding(64, WIDTH)
        self.blocks = nn.Sequential(*(FieldBlock(geometric) for _ in range(LAYERS)))
        self.output = nn.Linear(WIDTH * (len(widths) + 1), 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, fields, category):
        tokens = [encode(x) for encode, x in zip(self.encoders, fields.split(self.widths, dim=1), strict=True)]
        x = torch.stack([*tokens, self.category(category)], dim=1)
        return self.output(self.blocks(x).flatten(1)).squeeze(-1)


def source(anchor_kind):
    raw = (pl.scan_parquet(sorted((VAL / "impressions").glob("*.parquet")))
           .select("feed_id", "user_id", "timestamp", "item_id", "target", "category_id", *NUMERIC)
           .explode("item_id", "target", "category_id", *NUMERIC).sort(KEYS).collect())
    p = pl.read_parquet(sorted(PREPARED.glob("*.parquet")),
                        columns=[*KEYS, "target", *RELATIVE, *PROFILE]).sort(KEYS)
    if not p.select(*KEYS, "target").equals(raw.select(*KEYS, "target")):
        raise ValueError("Raw and prepared rows disagree")
    c = pl.read_parquet(sorted(CONTEXT.glob("*.parquet")), columns=[*KEYS, *HISTORY]).sort(KEYS)
    if not c.select(KEYS).equals(raw.select(KEYS)):
        raise ValueError("Context rows disagree")
    feed, item, user, timestamp, y = (raw[name].to_numpy()
        for name in (*KEYS, "user_id", "timestamp", "target"))
    ids, starts, sizes = np.unique(feed, return_index=True, return_counts=True)
    fit = timestamp <= FIT_END
    original_fit = load_scores(raw.filter(pl.Series(fit)), True)
    original_hold = load_scores(raw.filter(pl.Series(~fit)), False)
    r02_reference = pl.read_parquet(R02 / "ensemble-validation.parquet").sort(KEYS)
    if not r02_reference.select(*KEYS, "target").equals(raw.filter(pl.Series(~fit)).select(*KEYS, "target")):
        raise ValueError("Validation keys/labels disagree with r02")
    seed_ranks = np.empty((len(raw), original_fit.shape[1]), np.float32)
    for is_fit, arr in ((fit, original_fit), (~fit, original_hold)):
        seed_ranks[is_fit] = np.column_stack([ordinal(feed[is_fit], item[is_fit], x) for x in arr.T])
    total = np.repeat(sizes, sizes)
    score = ordinal(feed, item, seed_ranks.mean(1))
    np.testing.assert_array_equal(score[~fit], r02_reference["score"].to_numpy())
    percentile = (score - .5) / total
    anchor = (.6 * np.log(percentile / (1. - percentile)) if anchor_kind == "logit"
              else 4 * percentile).astype(np.float32)
    ranks = np.column_stack((percentile, seed_ranks.mean(1) / total, np.ptp(seed_ranks, axis=1) / total))
    groups = (raw.select(NUMERIC[:3]).to_numpy(), raw.select(NUMERIC[3:]).to_numpy(),
              p.select(RELATIVE).to_numpy(), p.select(PROFILE).to_numpy(),
              c.select(HISTORY).to_numpy(), ranks)
    x = np.column_stack(groups).astype(np.float32)
    means = np.nanmedian(np.where(np.isfinite(x[fit]), x[fit], np.nan), axis=0)
    x = np.where(np.isfinite(x), x, means)
    x = ((x - means) / x[fit].std(0).clip(1e-5)).clip(-8, 8)
    category = raw["category_id"].to_numpy().astype(np.int64)
    if category.min() < 0 or category.max() >= 64:
        raise ValueError("Invalid reported candidate category")
    return (x, category, anchor, y, score, feed, item,
            tuple(g.shape[1] for g in groups), ids, starts, sizes, user[starts], timestamp[starts])


def batches(feed_indices, starts, sizes):
    for i in range(0, len(feed_indices), BATCH):
        f = feed_indices[i:i+BATCH]
        n = sizes[f]
        group = np.repeat(np.arange(len(f)), n)
        rows = np.hstack([np.arange(starts[a], starts[a] + count) for a, count in zip(f, n, strict=True)])
        yield rows, group, len(f)


def listnet(scores, labels, group, size):
    maxima = scores.detach().new_full((size,), -torch.inf)
    maxima.scatter_reduce_(0, group, scores.detach(), reduce="amax")
    delta = scores - maxima[group]
    z = scores.new_zeros(size).scatter_add_(0, group, delta.exp())
    mass = scores.new_zeros(size).scatter_add_(0, group, labels)
    utility = scores.new_zeros(size).scatter_add_(0, group, delta * labels)
    return (z.log() - utility / mass.clamp_min(1)).mean()


def checks():
    weights = torch.tensor([[.75, .25], [.25, .75]], dtype=torch.float64)
    values = torch.tensor([[1., -4.], [9., 1.]], dtype=torch.float64, requires_grad=True)
    geometry = value_pool(weights, values, True)
    arithmetic = value_pool(weights, values, False)
    expected = torch.stack(((values[0].abs()+1e-6)**.75 * (values[1].abs()+1e-6)**.25,
                            (values[0].abs()+1e-6)**.25 * (values[1].abs()+1e-6)**.75))
    torch.testing.assert_close(geometry, expected * values.sign())
    assert torch.all(geometry.abs() <= arithmetic.abs() + 1e-14)
    geometry.sum().backward()
    assert torch.isfinite(values.grad).all()


def compare(data):
    x, category, anchor, labels, old, feed, item, widths, ids, starts, sizes, user, times = data
    valid = times > FIT_END
    known_hold = user[valid & (user > 0)]
    chosen = np.flatnonzero(~valid & ((user <= 0) | ~np.isin(user, known_hold)))
    rng = np.random.default_rng(SEED)
    train_feeds = np.sort(rng.choice(chosen, N_TRAIN, replace=False))
    out_feeds = np.flatnonzero(valid)
    orders = [rng.permutation(train_feeds) for _ in range(EPOCHS)]
    keep = np.repeat(valid, sizes)
    augmented, cat, base, target = map(torch.from_numpy, (x, category, anchor, labels.astype(np.float32)))
    predictions = {"r02": old[keep]}
    losses = {}
    elapsed = {}
    params = {}
    top_change = {}
    for name, geometric in (("arithmetic", False), ("pollen", True)):
        begin = time.monotonic()
        torch.manual_seed(SEED)
        model = FieldHead(widths, geometric)
        params[name] = sum(p.numel() for p in model.parameters())
        with torch.no_grad():
            assert torch.count_nonzero(model(augmented[:64], cat[:64])) == 0
        optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.02)
        losses[name] = []
        for order in orders:
            model.train()
            records = []
            for r, g, n in batches(order, starts, sizes):
                optimizer.zero_grad(set_to_none=True)
                live = base[r] + model(augmented[r], cat[r])
                loss = listnet(live, target[r], torch.from_numpy(g), n)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                records.append(float(loss.detach()))
            losses[name].append(float(np.mean(records)))
        model.eval()
        with torch.no_grad():
            raw = np.concatenate([(base[r] + model(augmented[r], cat[r])).numpy()
                                  for r, _, _ in batches(out_feeds, starts, sizes)])
        predictions[name] = ordinal(feed[keep], item[keep], raw)
        elapsed[name] = time.monotonic() - begin
        print(name, losses[name], elapsed[name], flush=True)
    assert params["pollen"] == params["arithmetic"]
    ndcg = {k: per_feed_ndcg(feed[keep], labels[keep], order)[1] for k, order in predictions.items()}
    for a in ("arithmetic", "pollen"):
        winner = predictions[a] == np.repeat(sizes[valid], sizes[valid])
        original_winner = predictions["r02"] == np.repeat(sizes[valid], sizes[valid])
        top_change[a] = np.add.reduceat((winner & ~original_winner).astype(np.int32),
                                       np.r_[0, np.cumsum(sizes[valid])[:-1]]) > 0
    groups = np.where(user[valid] > 0, user[valid], -ids[valid].astype(np.int64) - 1)
    early = times[valid] <= TUNE_END
    result = {}
    for s, subset in (("early", early), ("late", ~early)):
        short = subset & (sizes[valid] <= 50)
        result[s] = {
            "feeds": int(subset.sum()),
            "ndcg": {k: float(a[subset].mean()) for k,a in ndcg.items()},
            "changed_top1_fraction": {k: float(a[subset].mean()) for k,a in top_change.items()},
            "comparisons": {
                f"pollen_vs_{k}": {
                    "all": paired_statistics((ndcg["pollen"] - ndcg[k])[subset], groups[subset]),
                    "short_delta": float((ndcg["pollen"] - ndcg[k])[short].mean()),
                    "order_oracle": float(np.maximum(ndcg["pollen"] - ndcg[k],0)[subset].mean()),
                } for k in ("arithmetic", "r02")
            },
        }
    metadata = {"parameter_counts": params, "train_rows": int(sizes[train_feeds].sum()),
                "train_feeds": len(train_feeds), "epochs": EPOCHS, "updates_per_arm": EPOCHS*((N_TRAIN+BATCH-1)//BATCH),
                "train_loss": losses, "runtime_seconds": elapsed}
    return {"metadata": metadata, "slices": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--anchor", choices=("logit", "linear"), default="logit")
    opt = parser.parse_args()
    torch.set_num_threads(opt.threads)
    torch.set_num_interop_threads(1)
    checks()
    report = compare(source(opt.anchor))
    report["metadata"]["anchor"] = opt.anchor
    opt.output.parent.mkdir(parents=True, exist_ok=True)
    opt.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

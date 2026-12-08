"""Train independent low-rank feature-cross and matched MLP rankers from scratch."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F

from experiments.neural_fulltrain_20261117.compare import ordinal
from experiments.target_039.terminal_mask.measure import ABSOLUTE_BOUNDS, ANCHOR, FEATURES, SOURCE, VAL, batches_for, evaluate
from neural_data import FeedData, collate_feeds
from neural_model import ranking_loss
from neural_train import FIT_END

SEEDS = (666, 42)
ARMS = ("mlp", "cross")
MILESTONES = (4, 16)
PER_PART = 4096
BATCH = 64
HISTORY = 128
WIDTH = 96
RANK = 24
CAT_WIDTH = 16
ROOT_SCALE = 128**0.5
PRIOR = Path("solution/item_priors.parquet")


def descriptors(batch):
    item_raw = batch["candidate_embeddings"]
    user_raw = batch["user_embedding"]
    history_raw = batch["history_embeddings"]
    item, user, hist = (F.normalize(t, dim=-1, eps=1e-6) for t in (item_raw, user_raw, history_raw))
    valid = ~batch["history_padding"] & history_raw.ne(0).any(dim=-1)
    age = torch.arange(hist.shape[1], dtype=hist.dtype, device=hist.device)
    recency = (-age / 32).exp2()
    weights = valid * recency
    recent = F.normalize((hist * weights[..., None]).sum(dim=1), dim=-1, eps=1e-6)
    same = batch["candidate_category"][..., None] == batch["history_category"][:, None, :]
    cosine = item @ hist.transpose(-1, -2)
    attention = 8 * cosine + same * 0.6 + recency.clamp_min(1e-9).log()
    attention = attention.masked_fill(~valid[:, None, :], -1e4).softmax(dim=-1) * valid[:, None, :]
    attended = attention @ hist
    user = user[:, None, :].expand_as(item)
    recent = recent[:, None, :].expand_as(item)
    scalars = torch.stack(((user * item).sum(dim=-1), (recent * item).sum(dim=-1),
                           (attended * item).sum(dim=-1), item_raw.ne(0).any(dim=-1).float()), dim=-1)
    fields = torch.cat((batch["candidate_features"], scalars, item * ROOT_SCALE, user * ROOT_SCALE,
                        item * user * 128., recent * ROOT_SCALE, attended * ROOT_SCALE, item * attended * 128.), dim=-1)
    return fields, batch["candidate_category"], batch["candidate_padding"]


class Interaction(nn.Module):
    def __init__(self, cross):
        super().__init__()
        self.cross = cross
        self.compress = nn.Linear(WIDTH, RANK, bias=False)
        self.expand = nn.Linear(RANK, WIDTH)
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, start, value):
        hidden = self.compress(value)
        update = start * self.expand(hidden) if self.cross else self.expand(F.gelu(hidden))
        return self.norm(value + update)


class NativeRanker(nn.Module):
    def __init__(self, numeric, cross, slate_interaction):
        super().__init__()
        self.slate_interaction = slate_interaction
        self.category = nn.Embedding(128, CAT_WIDTH)
        self.projection = nn.Sequential(nn.Linear(numeric + CAT_WIDTH, WIDTH), nn.GELU(), nn.LayerNorm(WIDTH))
        self.interactions = nn.ModuleList([Interaction(cross) for _ in range(3)])
        self.deep = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, RANK), nn.GELU())
        self.output = nn.Linear(WIDTH * 2 + RANK, 1)

    def forward(self, fields, category, padding):
        root = self.projection(torch.cat((fields, self.category(category)), dim=-1))
        crossed = root
        for layer in self.interactions:
            crossed = layer(root, crossed)
        visible = (~padding)[..., None]
        feed = (root * visible).sum(dim=1, keepdim=True) / visible.sum(dim=1, keepdim=True).clamp_min(1)
        context = root * feed if self.slate_interaction else feed.expand_as(root)
        result = self.output(torch.cat((crossed, self.deep(root), context), dim=-1)).squeeze(-1)
        return result.masked_fill(padding, 0.)


def make_models(seeds, features, slate_interaction):
    models = {}
    for seed in seeds:
        for role in ARMS:
            torch.manual_seed(seed)
            models[f"{role}_{seed}"] = NativeRanker(features, role == "cross", slate_interaction)
        for left, right in zip(models[f"mlp_{seed}"].parameters(), models[f"cross_{seed}"].parameters(), strict=True):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
    return models


def check_batch(models, batch, seed):
    x = descriptors(batch)
    model = models[f"cross_{seed}"]
    with torch.no_grad():
        first = model(*x)
        torch.testing.assert_close(first, models[f"mlp_{seed}"](*x), rtol=0, atol=0)
        reversed_rows = tuple(v.flip(1) for v in x)
        torch.testing.assert_close(first, model(*reversed_rows).flip(1), rtol=1e-5, atol=2e-6)
        changed = torch.where(x[2][..., None], x[0] + 3., x[0])
        torch.testing.assert_close(first, model(changed, *x[1:]), rtol=0, atol=1e-6)
        if x[2][0, :3].any():
            raise ValueError("Expected at least three real candidates in the fixture")
        edited = x[0].clone()
        edited[0, 2] += 1.
        after = model(edited, *x[1:])
        margin_change = abs(float((after[0, 0] - after[0, 1]) - (first[0, 0] - first[0, 1])))
        if model.slate_interaction and margin_change <= 1e-6:
            raise ValueError("Slate input failed to change the relative scores of two fixed candidates")
    return {"feeds": len(first), "all_finite": bool(torch.isfinite(first).all()),
            "valid_rows": int((~x[2]).sum()), "padded_rows": int(x[2].sum()), "neighbor_margin_change": margin_change}


def part_data(path, config, normalization, priors):
    data = FeedData(SOURCE, files=[path], prior_table=priors, feature_names=config["feature_names"],
                    features=FEATURES.parent / "train" / path.name, history_limit=HISTORY)
    data.set_normalization(normalization)
    return data


def make_optimizer(models, rate):
    return {name: torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.01) for name, model in models.items()}


def optimize(models, optimizers, data, plan, position=None):
    start = time.monotonic()
    totals = {name: 0. for name in models}
    candidates = 0
    bins = torch.tensor(ABSOLUTE_BOUNDS)
    for model in models.values():
        model.train()
    for draw in plan:
        batch = collate_feeds([data[int(index)] for index in draw])
        x = descriptors(batch)
        pad = x[-1]
        targets = batch["target"]
        offset = None if position is None else position[torch.bucketize(batch["position"].contiguous(), bins)]
        candidates += int((~pad).sum())
        for name, model in models.items():
            logits = model(*x)
            if offset is not None:
                logits = logits + offset
            objective = ranking_loss(logits, targets, pad, "listnet")
            optimizer = optimizers[name]
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            totals[name] += float(objective.detach())
    return {"actual_steps_per_arm": len(plan), "candidate_examples_per_arm": candidates,
            "elapsed_seconds": time.monotonic()-start, "mean_listnet": {k: v / len(plan) for k,v in totals.items()}}


@torch.inference_mode()
def forecasts(models, data, held):
    times = np.diff(data.history_offsets)[held]
    sizes = np.diff(data.offsets)[held]
    order = held[np.lexsort((sizes, times // 32))]
    matrix = {name: np.full(len(data.keys), np.nan, dtype=np.float32) for name in models}
    for model in models.values():
        model.eval()
    for start in range(0, len(order), BATCH):
        draws = order[start:start+BATCH]
        batch = collate_feeds([data[int(ix)] for ix in draws])
        x = descriptors(batch)
        dst = np.concatenate([np.arange(data.offsets[ix], data.offsets[ix+1]) for ix in draws])
        for name, model in models.items():
            matrix[name][dst] = model(*x)[~x[-1]].numpy()
    out = {}
    for name, values in matrix.items():
        if int(np.isfinite(values).sum()) != 662210:
            raise ValueError(f"Missing predictions for {name}")
        score_table = data.keys.with_columns(pl.Series("target", data.targets.numpy(), dtype=pl.Int8), pl.Series("score", values))
        out[name] = score_table.filter(pl.col("score").is_finite()).sort("feed_id", "item_id")
    return out


def run(threads, seeds, slate_interaction):
    started = time.monotonic()
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    config = torch.load(ANCHOR, map_location="cpu", weights_only=True)
    pos = json.loads(ANCHOR.with_name("run.json").read_text())["pretraining"]
    if pos["position_upper_bounds"] != list(ABSOLUTE_BOUNDS):
        raise ValueError("Unexpected production position model")
    priors = pl.read_parquet(PRIOR)
    randomized = FeedData(VAL, features=FEATURES, prior_table=priors, feature_names=config["feature_names"], history_limit=HISTORY)
    times, users = randomized.feeds["timestamp"].to_numpy(), randomized.feeds["user_id"].to_numpy()
    fit, held = np.flatnonzero(times <= FIT_END), np.flatnonzero(times > FIT_END)
    fit = fit[(users[fit] <= 0) | ~np.isin(users[fit], users[held])]
    if (len(fit), len(held)) != (7533, 6880):
        raise ValueError("Expect the fixed randomized split without known-user intersections")
    normalization = randomized.fit_normalization(fit)
    fixture = collate_feeds([randomized[int(ix)] for ix in fit[:8]])
    models = make_models(seeds, descriptors(fixture)[0].shape[-1], slate_interaction)
    preflight = check_batch(models, fixture, seeds[0])
    params = {name: sum(p.numel() for p in model.parameters()) for name, model in models.items()}
    print(json.dumps({"preflight": preflight, "parameters": params}), flush=True)
    position = torch.tensor(pos["position_bias"], dtype=torch.float32)
    parts = sorted((SOURCE / "impressions").glob("*.parquet"))
    if len(parts) != 16:
        raise ValueError("Expected the sixteen fixed raw parts")
    parts = [parts[ix] for ix in np.random.default_rng(666).permutation(len(parts))]
    all_known_r = np.unique(users[users > 0])
    training, states, membership = [], {}, []
    optimizer = make_optimizer(models, 0.0005)
    for step, path in enumerate(parts, 1):
        p = part_data(path, config, normalization, priors)
        if p.feeds["timestamp"].max() >= times.min():
            raise ValueError("Production data and randomized data overlap in time")
        eligible = p.feeds.filter(~pl.col("user_id").is_in(pl.Series(all_known_r).implode()))
        subset = eligible.sort(pl.col("feed_id").hash(seed=666), "feed_id").head(PER_PART)["feed_id"].to_numpy()
        if len(subset) != PER_PART:
            raise ValueError(f"Missing {PER_PART} disjoint feeds in {path.name}")
        ids = p.feeds["feed_id"].to_numpy()
        selected = np.flatnonzero(np.isin(ids, subset))
        assert len(selected) == PER_PART
        plan = batches_for(p, selected, BATCH, 666 + step)
        record = optimize(models, optimizer, p, plan, position)
        membership.extend(ids[np.concatenate(plan)].tolist())
        training.append({"part": path.name, "selected_feeds": len(selected), **record})
        print(json.dumps({"production_shards_completed": step, **training[-1]}), flush=True)
        if step in MILESTONES:
            states[step] = {name: deepcopy(model.state_dict()) for name, model in models.items()}
        del p
    if len(membership) != 65536 or len(set(membership)) != 65536:
        raise ValueError("Unexpected number of distinct production slates")
    stages, predictions = {}, {}
    plan = batches_for(randomized, fit, BATCH, 667)
    for count, arms in states.items():
        for name, model in models.items():
            model.load_state_dict(arms[name])
        result = optimize(models, make_optimizer(models, 0.0001), randomized, plan)
        suffix = f"_{count * PER_PART}"
        stages[count * PER_PART] = result
        print(json.dumps({"randomized_after": count * PER_PART, **result}), flush=True)
        predictions.update({name + suffix: frame for name, frame in forecasts(models, randomized, held).items()})
    contrasts = []
    for s in seeds:
        for count in MILESTONES:
            cross, control = f"cross_{s}_{count*PER_PART}", f"mlp_{s}_{count*PER_PART}"
            contrasts.extend(((cross, control), (f"preserve_sid_{cross}", f"preserve_sid_{control}"),
                              (cross, "r02"), (f"preserve_sid_{cross}", "sid"), (f"preserve_sid_{control}", "sid")))
        for role in ARMS:
            contrasts.append((f"{role}_{s}_65536", f"{role}_{s}_16384"))
    if len(seeds) > 1:
        for count in MILESTONES:
            for role in ARMS:
                frames = [predictions[f"{role}_{seed}_{count*PER_PART}"] for seed in seeds]
                feed, item = (frames[0][name].to_numpy() for name in ("feed_id", "item_id"))
                keys = frames[0].select("feed_id", "item_id", "target")
                if not all(frame.select("feed_id", "item_id", "target").equals(keys) for frame in frames):
                    raise ValueError("Seed predictions must have matching keys and labels")
                ranks = np.stack([ordinal(feed, item, frame["score"].to_numpy()) for frame in frames])
                combined = ranks.mean(axis=0)
                predictions[f"{role}_ensemble_{count*PER_PART}"] = keys.with_columns(pl.Series("score", combined))
            cross, control = f"cross_ensemble_{count*PER_PART}", f"mlp_ensemble_{count*PER_PART}"
            contrasts.extend(((cross, control), (f"preserve_sid_{cross}", f"preserve_sid_{control}"),
                              (cross, "r02"), (f"preserve_sid_{cross}", "sid"), (f"preserve_sid_{control}", "sid")))
        for role in ARMS:
            contrasts.append((f"{role}_ensemble_65536", f"{role}_ensemble_16384"))
    return {"seeds": seeds, "window": HISTORY, "parameters": params, "preflight": preflight, "batch_size": BATCH,
            "slate_interaction": slate_interaction,
            "production": training, "randomized": stages, "randomized_fit_feeds": len(fit),
            "production_order_sha256": hashlib.sha256(np.asarray(membership, dtype="<i8").tobytes()).hexdigest(),
            "validation": evaluate(randomized, predictions, contrasts), "elapsed_seconds": time.monotonic()-started}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--slate-interaction", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.threads, args.seeds, args.slate_interaction), indent=2, allow_nan=False)+"\n")

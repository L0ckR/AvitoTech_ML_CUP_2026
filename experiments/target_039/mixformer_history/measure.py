"""A matched test of feature-specific history queries on the eight highest r02 items."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F

from experiments.neural_fulltrain_20261117.compare import KEYS, digest, ordinal, paired_bootstrap, per_feed_ndcg
from experiments.target_039.retrieval.measure import FIT_END, OOF, R02, TUNE_END, VAL, padded
from experiments.target_039.top_policy.measure import checked_scores
from research.semantic_ids_20261118.quantize import load_vectors

HERE = Path(__file__).resolve().parent
SID = Path("solution/sid-next-item-20261118/per_feed.parquet")
BASE_SEEDS = (666, 42, 2026)
SEEDS = (666, 42)
ARMS = ("grouped", "shared")
HISTORY, K, WIDTH = 64, 8, 16
EPOCHS, BATCH = 6, 128
NUMERIC = [f"f{i}" for i in range(1, 6)]
ITEM_INDEX = "item_id__embedding_idx"
EVENT_KEYS = [f"history__{key}" for key in (ITEM_INDEX, "category_id", "event_type", "event_source")]
SLOT = -0.1 * np.log1p(np.arange(K, dtype=np.float32))


def packed_vectors(indices, table):
    if np.any((indices < -1) | (indices >= len(table))):
        raise ValueError("Invalid raw item vector index")
    values = np.array(table[np.maximum(indices, 0)], copy=True)
    values[indices < 0] = 0
    return values


def candidate_order(feed, item, rank):
    return np.lexsort((item, -rank, feed))


def load_inputs():
    source = pl.scan_parquet(sorted((VAL / "impressions").glob("*.parquet")))
    meta = source.select(
        "feed_id", "user_id", "timestamp", "user_embedding",
        pl.col("item_id").list.len().alias("size"),
        pl.col(EVENT_KEYS[0]).list.len().alias("history_size"),
        *[pl.col(key).list.head(HISTORY) for key in EVENT_KEYS],
    ).sort("feed_id").collect()
    candidate_fields = ["item_id", ITEM_INDEX, "category_id", *NUMERIC]
    rows = source.select("feed_id", *candidate_fields).explode(candidate_fields).sort(KEYS).collect()
    if rows.select(pl.struct(KEYS).n_unique()).item() != len(rows):
        raise ValueError("Randomized rows must have unique candidate keys")
    feed, item = (rows[key].to_numpy() for key in KEYS)
    ids, starts, sizes = np.unique(feed, return_index=True, return_counts=True)
    np.testing.assert_array_equal(ids, meta["feed_id"])
    np.testing.assert_array_equal(sizes, meta["size"])
    timestamps = meta["timestamp"].to_numpy()
    users = meta["user_id"].to_numpy().astype(np.int64)
    chrono_fit = timestamps <= FIT_END
    new_user_hold = (users > 0) & np.isin(users, users[~chrono_fit])
    fit = chrono_fit & ~new_user_hold
    if (int(chrono_fit.sum()), int(fit.sum()), int((~chrono_fit).sum())) != (7543, 7533, 6880):
        raise ValueError("The randomized roster or user exclusion changed")
    if not np.array_equal(meta.filter(chrono_fit).select("feed_id", "timestamp", "user_id").to_numpy(),
                          pl.read_parquet(OOF / "folds.parquet").sort("feed_id")
                          .select("feed_id", "timestamp", "user_id").to_numpy()):
        raise ValueError("Fit OOF source roster mismatch")
    oof_meta = pl.read_parquet(OOF / "folds.parquet")
    if oof_meta.group_by("user_group").agg(pl.col("fold").n_unique())["fold"].max() != 1:
        raise ValueError("OOF predictions do not preserve user groups")
    fit_rows = np.repeat(chrono_fit, sizes)
    fit_keys = (source.filter(pl.col("timestamp") <= FIT_END).select("feed_id", "item_id", "target")
                .explode("item_id", "target").sort(KEYS).collect())
    held_keys = rows.filter(~fit_rows).select(KEYS)
    np.testing.assert_array_equal(fit_keys.select(KEYS).to_numpy(), rows.filter(fit_rows).select(KEYS).to_numpy())
    if len(held_keys) != 662210:
        raise ValueError("Unexpected held candidate count")

    raw_score = np.empty((len(rows), len(BASE_SEEDS)), dtype=np.float32)
    provenance = {"oof_folds": digest(OOF / "folds.parquet")}
    for j, seed in enumerate(BASE_SEEDS):
        fit_file = OOF / f"oof_nn_seed-{seed}.parquet"
        held_file = R02 / f"seed-{seed}" / "validation_predictions.parquet"
        raw_score[fit_rows, j] = checked_scores(fit_file, fit_keys, labels=True)
        raw_score[~fit_rows, j] = checked_scores(held_file, held_keys, labels=False)
        provenance[f"fit_r02_{seed}"] = digest(fit_file)
        provenance[f"held_r02_{seed}"] = digest(held_file)
    archive = R02 / "ensemble-validation.parquet"
    archived = checked_scores(archive, held_keys, labels=False)
    provenance["held_r02_ensemble"] = digest(archive)
    per_seed = np.stack([ordinal(feed, item, x) for x in raw_score.T], axis=-1)
    rank = ordinal(feed, item, per_seed.mean(axis=-1))
    np.testing.assert_array_equal(rank[~fit_rows], archived)

    order = candidate_order(feed, item, rank)
    index = order[starts[:, None] + np.minimum(np.arange(K), sizes[:, None] - 1)]
    valid = np.arange(K) < sizes[:, None]
    flat_y = np.zeros(len(rows), dtype=np.float32)
    flat_y[fit_rows] = fit_keys["target"].to_numpy()
    fit_y = np.where(valid, flat_y[index], 0)
    if fit_y[~chrono_fit].any():
        raise ValueError("Unexpected held outcome in training preparation")

    tab = rows.select(NUMERIC).to_numpy().astype(np.float32)
    finite = np.isfinite(tab)
    placed = np.where(finite, tab, -np.inf)
    relative = np.stack([ordinal(feed, item, value)[index] / sizes[:, None] for value in placed.T], axis=-1)
    numeric = np.where(finite[index], tab[index], 0)
    actual_fit = valid & fit[:, None]
    center = numeric[actual_fit].mean(axis=0, dtype=np.float64)
    scale = numeric[actual_fit].std(axis=0, dtype=np.float64).clip(1e-6)
    numeric = ((numeric - center) / scale).clip(-7, 7).astype(np.float32)

    avg = np.add.reduceat(raw_score, starts, axis=0) / sizes[:, None]
    variance = np.add.reduceat(raw_score ** 2, starts, axis=0) / sizes[:, None] - avg ** 2
    standardized = ((raw_score[index] - avg[:, None]) / np.sqrt(variance.clip(1e-6))[:, None]).clip(-7, 7)
    histories = meta["history_size"].to_numpy()
    size_features = np.stack((np.log1p(sizes) / 5, np.log1p(histories) / 5), axis=-1)
    context = np.concatenate((
        standardized, per_seed[index] / sizes[:, None, None], rank[index, None] / sizes[:, None, None],
        np.broadcast_to(size_features[:, None], (*index.shape, 2)),
    ), axis=-1)
    group_1 = np.concatenate((numeric[..., :3], relative[..., :3]), axis=-1)
    group_2 = np.concatenate((numeric[..., 3:], relative[..., 3:]), axis=-1)
    category = rows["category_id"].to_numpy()[index].astype(np.int64)

    raw_embeddings = load_vectors(VAL)
    history_channels = [padded(meta, key, HISTORY) for key in EVENT_KEYS]
    history_codes = np.stack(history_channels[1:], axis=-1)
    if (category.min() < 0 or category.max() >= 128 or history_codes.min() < -1
            or history_codes.max() >= 128 or raw_embeddings.shape[1] != 128):
        raise ValueError("Unexpected category or embedding representation")
    arrays = (
        packed_vectors(rows[ITEM_INDEX].to_numpy()[index], raw_embeddings), np.vstack(meta["user_embedding"].to_list()),
        group_1, group_2, context, category, packed_vectors(history_channels[0], raw_embeddings),
        history_codes.clip(min=0).astype(np.uint8), np.arange(HISTORY) < histories[:, None],
        valid, np.broadcast_to(SLOT, valid.shape).copy(), fit_y,
    )
    float_inputs = {1, 2, 3, 4, 10, 11}
    tensors = tuple(torch.from_numpy(x.astype(np.float32, copy=False) if j in float_inputs else x)
                    for j, x in enumerate(arrays))
    return {
        "inputs": tensors, "fit": np.flatnonzero(fit), "held": np.flatnonzero(~chrono_fit),
        "meta": meta.select("feed_id", "user_id", "timestamp", "size", "history_size"),
        "keys": rows.select(KEYS), "rank": rank, "starts": starts, "sizes": sizes,
        "index": index, "valid": valid, "category": category, "support": {
            "fit_rows_with_shortlist_positive": int((fit_y[fit].sum(axis=1) > 0).sum()),
            "fit_feeds_excluded_known_users": int((chrono_fit & ~fit).sum()),
            "fit_event_slots": int(np.minimum(histories[fit], HISTORY).sum()),
            "held_event_slots": int(np.minimum(histories[~chrono_fit], HISTORY).sum()),
            "fit_source_candidate_rows": int(sizes[fit].sum()),
        }, "provenance": provenance,
    }


class HistoryReadout(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.semantic = nn.Linear(3 * 128, WIDTH)
        self.first = nn.Linear(6, WIDTH)
        self.later = nn.Linear(4, WIDTH)
        self.context = nn.Linear(9 + 8, WIDTH)
        self.category = nn.Embedding(128, 8, padding_idx=0)
        self.normalize = nn.LayerNorm(WIDTH)
        self.query = nn.Linear(WIDTH, WIDTH, bias=False)
        self.query_id = nn.Parameter(torch.randn(4, WIDTH) / WIDTH ** 0.5)
        self.event_item = nn.Linear(128, WIDTH, bias=False)
        self.event_category = nn.Embedding(128, WIDTH, padding_idx=0)
        self.event_type = nn.Embedding(128, WIDTH, padding_idx=0)
        self.event_source = nn.Embedding(128, WIDTH, padding_idx=0)
        self.age = nn.Embedding(HISTORY, WIDTH)
        self.event_normalize = nn.LayerNorm(WIDTH)
        self.empty = nn.Parameter(torch.zeros(1, 1, WIDTH))
        self.key = nn.Linear(WIDTH, WIDTH, bias=False)
        self.value = nn.Linear(WIDTH, WIDTH, bias=False)
        self.output = nn.Sequential(nn.Linear(8 * WIDTH, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, candidate, user, first, later, context, category, events, codes, present, valid, offset):
        count, items = category.shape
        c = F.normalize(candidate.float(), dim=-1) * 128 ** 0.5
        u = F.normalize(user, dim=-1).unsqueeze(1).expand_as(c) * 128 ** 0.5
        fields = torch.stack((
            self.semantic(torch.cat((c, u, u*c), dim=-1)),
            self.first(first), self.later(later),
            self.context(torch.cat((context, self.category(category)), dim=-1)),
        ), dim=-2)
        fields = self.normalize(fields)
        exchange = fields.reshape(count, items, 4, 4, WIDTH // 4).transpose(-3, -2).flatten(-2)
        mixed = (fields + exchange) * (0.5 ** 0.5)
        query = mixed.mean(dim=-2, keepdim=True).expand_as(mixed) if self.arm == "shared" else mixed
        query = self.query(query + self.query_id).reshape(count, items * 4, WIDTH)
        age = torch.arange(HISTORY, device=events.device)
        code_category, code_type, code_source = codes.long().unbind(-1)
        memory = (
            self.event_item(F.normalize(events.float(), dim=-1) * 128 ** 0.5)
            + self.event_category(code_category) + self.event_type(code_type) + self.event_source(code_source)
            + self.age(age)
        )
        memory = self.event_normalize(torch.cat((memory, self.empty.expand(count, -1, -1)), dim=1))
        mask = torch.cat((present, torch.ones_like(present[:, :1])), dim=1)
        weights = (query @ self.key(memory).transpose(-2, -1)) / WIDTH ** 0.5
        weights = weights.masked_fill(~mask[:, None], -1e9).softmax(dim=-1)
        attended = (weights @ self.value(memory)).reshape(count, items, 4 * WIDTH)
        correction = self.output(torch.cat((mixed.flatten(-2), attended), dim=-1)).squeeze(-1)
        return (offset + 0.25 * correction.tanh()).masked_fill(~valid, -1e9)


def batch_at(tensors, ids):
    return tuple(x[ids] for x in tensors)


def listnet(scores, positives):
    counts = positives.sum(dim=-1)
    per_feed = -(positives * scores.log_softmax(dim=-1)).sum(dim=-1) / counts.clamp_min(1)
    return per_feed.sum() / (counts > 0).sum().clamp_min(1)


@torch.no_grad()
def preflight(model, inputs, first_batch, startup):
    args = batch_at(inputs, first_batch)[:-1]
    logits = model(*args)
    expected = args[-1].masked_fill(~args[-2], -1e9)
    if startup:
        torch.testing.assert_close(logits, expected, rtol=0, atol=0)
    if not logits.isfinite().all():
        raise ValueError("History readout has nonfinite predictions")
    perm = torch.arange(K - 1, -1, -1)
    candidate_axes = (0, 2, 3, 4, 5, 9, 10)
    shuffled = [x[:, perm] if j in candidate_axes else x for j, x in enumerate(args)]
    torch.testing.assert_close(model(*shuffled), logits[:, perm], rtol=2e-6, atol=2e-7)
    with_padding = list(args)
    with_padding[6] = torch.where(args[8][..., None], args[6], 127)
    with_padding[7] = torch.where(args[8][..., None], args[7], 127)
    torch.testing.assert_close(model(*with_padding), logits, rtol=2e-6, atol=2e-7)
    no_history = list(args)
    no_history[8] = torch.zeros_like(args[8])
    if not model(*no_history).isfinite().all():
        raise ValueError("Invalid predictions without history")


def train_arm(data, seed, arm):
    torch.manual_seed(seed)
    model = HistoryReadout(arm)
    inputs, fit, held = (data[k] for k in ("inputs", "fit", "held"))
    first_batch = fit[:16]
    preflight(model, inputs, first_batch, startup=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.03)
    generator = np.random.default_rng(seed)
    order_hash = hashlib.sha256()
    steps, losses = 0, []
    for _ in range(EPOCHS):
        sequence = generator.permutation(fit)
        order_hash.update(sequence.tobytes())
        running = 0.
        for start in range(0, len(sequence), BATCH):
            ids = sequence[start:start+BATCH]
            *args, y = batch_at(inputs, ids)
            optimizer.zero_grad(set_to_none=True)
            loss = listnet(model(*args), y)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite shortlist loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            running += float(loss.detach()) * len(ids)
            steps += 1
        losses.append(running / len(sequence))
    model.eval()
    preflight(model, inputs, first_batch, startup=False)
    with torch.inference_mode():
        scores = np.concatenate([model(*batch_at(inputs, held[start:start+BATCH])[:-1]).numpy()
                                 for start in range(0, len(held), BATCH)])
    return scores, {
        "arm": arm, "seed": seed, "steps": steps, "fit_feeds": len(fit),
        "loss_by_epoch": losses, "batch_order_sha256":order_hash.hexdigest(),
        "parameters":sum(p.numel() for p in model.parameters()),
        "readout_weight_l2":float(model.output[-1].weight.detach().norm()),
    }


def reorder(score, base, slots, mask, item):
    order = np.lexsort((item[slots], -np.where(mask, score, -np.inf)), axis=1)
    target = np.take_along_axis(slots, order, axis=1)[mask]
    source = slots[mask]
    if len(np.unique(source)) != len(source) or not np.array_equal(np.sort(target), np.sort(source)):
        raise ValueError("A rank assignment left the fixed shortlist")
    result = base.copy()
    result[target] = base[source]
    return result


def summarize(data, scores):
    held = data["held"]
    meta = data["meta"][held]
    held_rows = np.repeat(np.isin(np.arange(len(data["sizes"])), held), data["sizes"])
    idx = np.cumsum(held_rows) - 1
    slots = idx[data["index"][held]]
    mask = data["valid"][held]
    base = data["rank"][held_rows]
    source = pl.scan_parquet(sorted((VAL / "impressions").glob("*.parquet")))
    truth = (source.filter(pl.col("timestamp") > FIT_END).select("feed_id", "item_id", "target")
             .explode("item_id", "target").sort(KEYS).collect())
    reference = pl.read_parquet(R02 / "ensemble-validation.parquet").sort(KEYS)
    if not truth.select(KEYS).equals(data["keys"].filter(held_rows)) or not truth.equals(reference.select(*KEYS, "target")):
        raise ValueError("The scored shortlist and held evaluation keys or labels differ")
    feed, item, y = (truth[k].to_numpy() for k in (*KEYS, "target"))
    _, initial = per_feed_ndcg(feed, y, base)
    ids = meta["feed_id"].to_numpy()
    users = meta["user_id"].to_numpy()
    clusters = np.where(users > 0, users, -ids.astype(np.int64)-1)
    counts = meta["size"].to_numpy()
    gate = (51 <= counts) & (counts <= 119)
    sid = pl.read_parquet(SID).join(meta.select("feed_id"), on="feed_id", how="semi").sort("feed_id")
    np.testing.assert_array_equal(sid["feed_id"], ids)
    np.testing.assert_allclose(initial, sid["r02"], rtol=0, atol=1e-12)
    incumbent = np.where(gate, sid["deployment_behavioral"].to_numpy(), initial)
    roll = {"r02": initial, "sid": incumbent}
    categories = data["category"][held, :3]
    i, j = np.triu_indices(3, 1)
    pair_y = y[slots[:, :3]]
    pair_support = ((categories[:, i] == categories[:, j]) & mask[:, i] & mask[:, j]
                    & (pair_y[:, i] != pair_y[:, j]))
    preferences = {"r02": (pair_y[:, i] - pair_y[:, j]) > 0}
    edits = {}
    for key, score in scores.items():
        adjusted = reorder(score, base, slots, mask, item)
        roll[key] = per_feed_ndcg(feed, y, adjusted)[1]
        roll[f"sid_{key}"] = np.where(gate, incumbent, roll[key])
        preferences[key] = (pair_y[:, i].astype(np.float32) - pair_y[:, j]) * (
            adjusted[slots[:, i]] - adjusted[slots[:, j]]) > 0
        edits[key] = adjusted[slots[:, 0]] != base[slots[:, 0]]
    oracle = reorder(y[slots].astype(np.float32), base, slots, mask, item)
    roll["oracle_shortlist"] = per_feed_ndcg(feed, y, oracle)[1]
    early = meta["timestamp"].to_numpy() <= TUNE_END
    contrasts = [("grouped","shared"), ("grouped","r02"), ("shared","r02"),
                 ("sid_grouped","sid"), ("sid_grouped","sid_shared")]
    contrasts.extend((f"grouped_{seed}", f"shared_{seed}") for seed in SEEDS)
    result = {}
    for name, take in (("early", early), ("late", ~early)):
        pairs = pair_support & take[:, None]
        result[name] = {
            "feeds": int(take.sum()),
            "ndcg": {key:float(value[take].mean()) for key,value in roll.items()},
            "comparisons": {f"{a}_vs_{b}":paired_bootstrap((roll[a] - roll[b])[take], clusters[take])
                            for a, b in contrasts},
            "top3_same_category_pair_count": int(pairs.sum()),
            "top3_same_category_accuracy": {key:float(value[pairs].mean()) for key, value in preferences.items()},
            "top1_changed_fraction": {key:float(value[take].mean()) for key,value in edits.items()},
            "segments": {
                label: {"feeds":int(segment.sum()),
                        "ndcg":{key:float(roll[key][segment].mean()) for key in ("r02", "grouped", "shared", "sid")}}
                for label, segment in [
                    ("up_to_50", take & (counts <= 50)),
                    ("51_to_119", take & gate),
                    ("at_least_120", take & (counts >= 120)),
                ]
            },
        }
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work-dir", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--threads", type=int, default=3)
    args = cli.parse_args()
    started = time.monotonic()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    data = load_inputs()
    protocol = digest(HERE / "protocol.json")
    code = digest(__file__)
    print(json.dumps({"support":data["support"], "protocol_sha256":protocol, "seconds":time.monotonic()-started}), flush=True)
    scores, training = {}, {}
    for seed in SEEDS:
        paired = {}
        for arm in ARMS:
            key = f"{arm}_{seed}"
            points = args.work_dir / f"{key}.npz"
            receipt = args.work_dir / f"{key}.json"
            if receipt.is_file():
                meta = json.loads(receipt.read_text())
                if (meta["protocol_sha256"] != protocol or meta["code_sha256"] != code
                        or meta["predictions_sha256"] != digest(points)):
                    raise ValueError("Cached run was produced by different code or protocol")
                bundle = np.load(points, allow_pickle=False)
                np.testing.assert_array_equal(bundle["feed_id"], data["meta"]["feed_id"].to_numpy()[data["held"]])
                scores[key], training[key] = bundle["score"], meta
            else:
                score, meta = train_arm(data, seed, arm)
                temporary = points.with_suffix(".partial.npz")
                np.savez(temporary, score=score, feed_id=data["meta"]["feed_id"].to_numpy()[data["held"]])
                temporary.replace(points)
                meta.update({"protocol_sha256":protocol, "code_sha256":code, "predictions_sha256":digest(points)})
                partial = receipt.with_suffix(".partial.json")
                partial.write_text(json.dumps(meta, indent=2) + "\n")
                partial.replace(receipt)
                scores[key], training[key] = score, meta
            paired[arm] = tuple(meta[key] for key in ("fit_feeds", "steps", "batch_order_sha256", "parameters"))
            print(json.dumps({**meta, "seconds":time.monotonic()-started}), flush=True)
        if paired["grouped"] != paired["shared"]:
            raise ValueError("Arms differ in allocated parameters, steps or roster")
    for arm in ARMS:
        scores[arm] = np.mean([scores[f"{arm}_{seed}"] for seed in SEEDS], axis=0)
    report = {"protocol_sha256":protocol, "code_sha256":code, "inputs":data["provenance"],
              "support":data["support"], "training":training, "splits":summarize(data, scores),
              "seconds":time.monotonic()-started}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

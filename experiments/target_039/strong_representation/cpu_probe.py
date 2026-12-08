"""Masked-history pretraining, a shuffled-target control, and independent full-slate ranking."""

import argparse
import json
import sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "retrieval"))
from measure import (
    FIT_END,
    R02,
    TRAIN,
    TUNE_END,
    VAL,
    load_vectors,
    paired_statistics,
    per_feed_ndcg,
)

HISTORY = (
    "history__item_id",
    "history__item_id__embedding_idx",
    "history__category_id",
    "history__event_type",
    "history__event_source",
)
CANDIDATE = (
    "item_id",
    "item_id__embedding_idx",
    "category_id",
    "target",
    *(f"f{i}" for i in range(1, 6)),
)
LENGTH = 64
WIDTH = 64
MASK_ALLOWED = 0.20
SEED = 557
END_AUX = int(datetime(2026, 9, 17, tzinfo=timezone.utc).timestamp())
START_AUX_EVAL = int(datetime(2026, 9, 18, tzinfo=timezone.utc).timestamp())


def cache(indices, vectors):
    used = indices.explode().drop_nulls()
    used = used.filter(used >= 0).unique().sort().to_numpy()
    lookup = np.full(len(vectors) + 1, len(used), dtype=np.int32)
    lookup[used] = np.arange(len(used), dtype=np.int32)
    value = np.zeros((len(used) + 1, 128), dtype=np.int8)
    for start in range(0, len(used), 131072):
        end = min(start + 131072, len(used))
        value[start:end] = vectors[used[start:end]]
    return lookup, value


def histories(source, root):
    lookup, vectors = cache(source[HISTORY[1]], load_vectors(root))
    words = np.zeros((len(source), LENGTH, 128), dtype=np.int8)
    tag = np.zeros((len(source), LENGTH, 3), dtype=np.int8)
    ids = np.zeros((len(source), LENGTH), dtype=np.int32)
    for row, (item, raw, category, event, channel) in enumerate(
        source.select(HISTORY).iter_rows()
    ):
        ref = np.asarray(raw, dtype=np.int64)
        index = lookup[ref]
        block = vectors[index]
        have = np.flatnonzero((np.asarray(item) > 0) & np.any(block, axis=1))
        seen_ids, seen_bytes = set(), set()
        j = 0
        for k in have:
            current = item[k]
            fingerprint = block[k].tobytes()
            if current in seen_ids or fingerprint in seen_bytes:
                continue
            seen_ids.add(current)
            seen_bytes.add(fingerprint)
            words[row, j] = block[k]
            ids[row, j] = current
            tag[row, j] = [category[k], event[k], channel[k]]
            j += 1
            if j == LENGTH:
                break
    return words, tag, ids


def read_pretrain(parts):
    source = (
        pl.scan_parquet(sorted((TRAIN / "impressions").glob("*.parquet"))[:parts])
        .select("feed_id", "timestamp", "user_id", *HISTORY)
        .filter(pl.col("user_id") > 0)
        .sort("timestamp", "feed_id")
        .unique("user_id", keep="first", maintain_order=True)
        .collect()
    )
    words, tags, identity = histories(source, TRAIN)
    timestamp = source["timestamp"].to_numpy()
    eligible = (identity > 0).sum(1) >= 8
    before = (timestamp < END_AUX) & eligible
    after = (timestamp >= START_AUX_EVAL) & eligible
    assert not np.isin(
        source["user_id"].to_numpy()[before], source["user_id"].to_numpy()[after]
    ).any()
    return (words, tags, identity), np.flatnonzero(before), np.flatnonzero(after)


def read_slates():
    paths = sorted((VAL / "impressions").glob("*.parquet"))
    source = (
        pl.scan_parquet(paths)
        .select(
            "feed_id", "timestamp", "user_id", "user_embedding", *CANDIDATE, *HISTORY
        )
        .sort("feed_id")
        .collect()
    )
    history = histories(source, VAL)
    index, embedding = cache(source["item_id__embedding_idx"], load_vectors(VAL))
    candidates = []
    for item_idx, category, labels, *factors in source.select(
        CANDIDATE[1:]
    ).iter_rows():
        x = embedding[index[np.asarray(item_idx, dtype=np.int64)]]
        numeric = np.asarray(factors, dtype=np.float32).T
        # Absolute scores and slate-relative scores both remain available.
        rel = (numeric - numeric.mean(0)) / numeric.std(0).clip(min=0.04)
        candidates.append(
            (
                x,
                np.asarray(category, dtype=np.int64),
                np.asarray(labels, dtype=np.float32),
                np.concatenate((numeric, rel.clip(-5, 5)), 1),
            )
        )
    user = source["user_embedding"].to_numpy()
    user = np.stack(user).astype(np.int8, copy=False)
    return (
        source.select("feed_id", "user_id", "timestamp", "item_id", "target"),
        history,
        user,
        candidates,
    )


class IndependentRanker(nn.Module):
    def __init__(self):
        super().__init__()
        self.item = nn.Linear(128, WIDTH, bias=False)
        self.user = nn.Linear(128, WIDTH, bias=False)
        self.category = nn.Embedding(64, WIDTH, padding_idx=0)
        self.kind = nn.Embedding(32, WIDTH, padding_idx=0)
        self.channel = nn.Embedding(64, WIDTH, padding_idx=0)
        self.position = nn.Embedding(LENGTH + 1, WIDTH)
        self.mask_word = nn.Parameter(torch.zeros(WIDTH))
        self.root_word = nn.Parameter(torch.zeros(WIDTH))
        self.norm = nn.LayerNorm(WIDTH)
        block = nn.TransformerEncoderLayer(
            WIDTH,
            4,
            WIDTH * 2,
            dropout=0,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.main = nn.TransformerEncoder(
            block, 2, norm=nn.LayerNorm(WIDTH), enable_nested_tensor=False
        )
        self.ssl = nn.Linear(WIDTH, 128)
        self.out = nn.Sequential(
            nn.Linear(3 * WIDTH + 12, WIDTH),
            nn.LayerNorm(WIDTH),
            nn.GELU(),
            nn.Linear(WIDTH, 1),
        )

    @staticmethod
    def scaled(value):
        return F.normalize(value.float(), dim=-1) * (128**0.5)

    def history(self, vectors, tags, identity, mask=None):
        x = (
            self.item(self.scaled(vectors))
            + self.category(tags[:, :, 0].long())
            + self.kind(tags[:, :, 1].long())
            + self.channel(tags[:, :, 2].long())
        )
        if mask is not None:
            x = torch.where(mask.unsqueeze(-1), self.mask_word, x)
        x = torch.cat([self.root_word.expand(len(x), 1, WIDTH), x], dim=1)
        pos = self.position(torch.arange(x.shape[1]))
        padding = F.pad(identity <= 0, (1, 0), value=False)
        return self.main(self.norm(x + pos), src_key_padding_mask=padding), padding

    def forward(self, history, user, item, cat, numeric):
        contextual, padding = self.history(*history)
        raw, u = self.scaled(item), self.scaled(user)
        token = self.norm(self.item(raw) + self.category(cat))
        query = token @ contextual.transpose(-1, -2) / WIDTH**0.5
        weight = query.masked_fill(padding[:, None], -1e4).softmax(dim=-1)
        summary = weight @ contextual
        raw_strength = raw.norm(dim=-1) > 0
        scalar = (raw * u[:, None]).sum(dim=-1) / 128
        return self.out(
            torch.cat(
                (
                    token,
                    summary,
                    self.user(u)[:, None].expand_as(token),
                    numeric,
                    scalar[:, :, None],
                    raw_strength[:, :, None],
                ),
                dim=-1,
            )
        ).squeeze(-1)


def masked_samples(triple, gen):
    words, tags, identity = triple
    mask = (torch.rand(identity.shape, generator=gen) < MASK_ALLOWED) & (identity > 0)
    users, at = torch.where(mask)
    category = tags[users, at, 0]
    targets = words[users, at]
    target_ids = identity[users, at]
    n = len(users)
    same_category = category[:, None] == category[None]
    identity_equal = target_ids[:, None] == target_ids[None]
    row = torch.arange(n)
    fake = row.clone()
    for code in category.unique():
        match = torch.where(category == code)[0]
        order = match[torch.randperm(len(match), generator=gen)]
        fake[order] = order.roll(1)
    possible = (users[fake] != users) & (target_ids[fake] != target_ids)
    # Same-item alternatives are excluded from the common denominator.
    same_category &= ~identity_equal
    same_category[row, row] = True
    return mask, users, at, targets, fake, possible, same_category


def aux_step(model, triple, gen, do_shuffle=False, audit=False):
    mask, users, at, targets, fake, possible, allowed = masked_samples(triple, gen)
    if not possible.any():
        return None
    context, _ = model.history(*triple, mask)
    predicted = F.normalize(model.ssl(context[users, at + 1]), dim=-1)
    target = F.normalize(targets.float(), dim=-1)
    score = (predicted @ target.T * 12).masked_fill(~allowed, -1e4)
    real = torch.arange(len(score))[possible]
    label = fake[possible] if do_shuffle else real
    loss = F.cross_entropy(score[possible], label)
    stats = {}
    if audit:
        vectors, _, ids = triple
        visible = (ids > 0) & ~mask
        pooled = F.normalize(
            (F.normalize(vectors.float(), dim=-1) * visible[:, :, None]).sum(1), dim=-1
        )
        simple = (pooled[users] @ target.T).masked_fill(~allowed, -1e4)
        stats = {
            "wins": int((score[possible].argmax(1) == real).sum()),
            "cosine_wins": int((simple[possible].argmax(1) == real).sum()),
            "negative_options": int(allowed[possible].sum()) - len(real),
        }
    return loss, len(real), stats


def tensors(data, ix):
    return tuple(torch.from_numpy(field[ix]) for field in data)


def pretrain(model, data, use, shuffle, batch):
    gen = torch.Generator().manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
    order = rng.permutation(use)
    steps, pairs, total_loss = 0, 0, 0.0
    model.train()
    for start in range(0, len(order), batch):
        result = aux_step(
            model, tensors(data, order[start : start + batch]), gen, shuffle
        )
        if result is None:
            continue
        loss, eligible, _ = result
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        total_loss += loss.item() * eligible
        steps += 1
        pairs += eligible
    return {
        "pretrain_steps": steps,
        "masked_targets": pairs,
        "loss": total_loss / pairs,
    }


@torch.inference_mode()
def audit_history(model, data, use, batch):
    gen = torch.Generator().manual_seed(SEED + 1)
    model.eval()
    count = wins = simple = negative_options = 0
    for start in range(0, len(use), batch):
        result = aux_step(
            model, tensors(data, use[start : start + batch]), gen, audit=True
        )
        if result is not None:
            _, eligible, details = result
            count += eligible
            wins += details["wins"]
            simple += details["cosine_wins"]
            negative_options += details["negative_options"]
    return {
        "queries": count,
        "recall_at_1_same_category": wins / count,
        "mean_visible_cosine_recall_at_1": simple / count,
        "negative_options_per_query": negative_options / count,
    }


def batches(rows, candidates, batch, epoch=None):
    size = np.array([len(candidates[i][0]) for i in rows])
    order = rows[np.argsort(size, kind="stable")]
    if epoch is None:
        return [order[i : i + batch] for i in range(0, len(order), batch)]
    rng = np.random.default_rng(SEED + epoch)
    # Mix neighboring feed lengths before grouping to avoid repeated groups.
    buckets = [
        rng.permutation(order[i : i + batch * 8])
        for i in range(0, len(order), batch * 8)
    ]
    order = np.concatenate(buckets)
    groups = [order[i : i + batch] for i in range(0, len(order), batch)]
    return [groups[x] for x in rng.permutation(len(groups))]


def pad_candidates(dataset, index):
    batch = [dataset[i] for i in index]
    b, n = len(batch), max(len(row[0]) for row in batch)
    word = np.zeros((b, n, 128), dtype=np.int8)
    cat = np.zeros((b, n), dtype=np.int64)
    target = np.zeros((b, n), dtype=np.float32)
    numeric = np.zeros((b, n, 10), dtype=np.float32)
    good = np.zeros((b, n), dtype=bool)
    for row, (a, c, y, f) in enumerate(batch):
        end = len(a)
        word[row, :end], cat[row, :end], target[row, :end], numeric[row, :end] = (
            a,
            c,
            y,
            f,
        )
        good[row, :end] = True
    return (torch.from_numpy(x) for x in (word, cat, target, numeric, good))


def adapt(model, history, user, candidates, rows, batch, epochs):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0006, weight_decay=0.02)
    losses = []
    for epoch in range(epochs):
        sums = count = 0
        for ix in batches(rows, candidates, batch, epoch):
            item, cat, target, features, valid = pad_candidates(candidates, ix)
            pred = model(
                tensors(history, ix), torch.from_numpy(user[ix]), item, cat, features
            )
            # The gain distribution is the same as the public ListNet implementation.
            label = target / target.sum(1, keepdim=True).clamp(min=1)
            loss = (
                -(label * pred.masked_fill(~valid, -1e4).log_softmax(1)).sum(1).mean()
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            sums += loss.item() * len(ix)
            count += len(ix)
        losses.append(sums / count)
        print(
            json.dumps({"randomized_fit_epoch": epoch, "loss": losses[-1]}), flush=True
        )
    return losses


@torch.inference_mode()
def score(model, history, user, candidates, rows, batch):
    model.eval()
    output = {}
    for ix in batches(rows, candidates, batch):
        item, cat, _, features, _ = pad_candidates(candidates, ix)
        value = model(
            tensors(history, ix), torch.from_numpy(user[ix]), item, cat, features
        ).numpy()
        for j, i in enumerate(ix):
            output[i] = value[j, : len(candidates[i][0])]
    return np.concatenate([output[i] for i in rows])


def compare(metadata, selected, values):
    final = metadata[selected]
    table = final.select(
        "feed_id", "user_id", "timestamp", "item_id", "target"
    ).explode("item_id", "target")
    table = table.with_columns([pl.Series(name, x) for name, x in values.items()]).sort(
        "feed_id", "item_id"
    )
    r02 = pl.read_parquet(R02 / "ensemble-validation.parquet").sort(
        "feed_id", "item_id"
    )
    if not r02.select("feed_id", "item_id", "target").equals(
        table.select("feed_id", "item_id", "target")
    ):
        raise ValueError("Archived baseline keys changed")
    combined = table.with_columns(r02["score"].alias("r02"))
    areas = {}
    for name, piece in (
        ("early", combined.filter(pl.col("timestamp") <= TUNE_END)),
        ("late", combined.filter(pl.col("timestamp") > TUNE_END)),
    ):
        feeds, y = (piece[c].to_numpy() for c in ("feed_id", "target"))
        _, ix = np.unique(feeds, return_index=True)
        user = piece["user_id"].to_numpy()[ix]
        clusters = np.where(user > 0, user, -feeds[ix].astype(np.int64) - 1)
        metrics = {
            arm: per_feed_ndcg(feeds, y, piece[arm].to_numpy())[1]
            for arm in ("r02", "masked_true", "matched_shuffle", "random_init")
        }
        areas[name] = {
            "ndcg": {key: float(value.mean()) for key, value in metrics.items()},
            "true_vs": {
                arm: paired_statistics(metrics["masked_true"] - metrics[arm], clusters)
                for arm in ("r02", "matched_shuffle", "random_init")
            },
        }
    return areas


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--aux-parts", type=int, default=4)
    p.add_argument("--aux-batch", type=int, default=48)
    p.add_argument("--slate-batch", type=int, default=32)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--aux-only", action="store_true")
    p.add_argument("--output", type=Path, default=HERE)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    model = IndependentRanker()
    before, use, heldout = read_pretrain(args.aux_parts)
    report = {
        "aux_fit_users": len(use),
        "aux_heldout_users": len(heldout),
        "aux_parts": args.aux_parts,
        "models": {},
    }
    print(json.dumps(report), flush=True)
    controls = {
        "masked_true": deepcopy(model),
        "matched_shuffle": deepcopy(model),
        "random_init": deepcopy(model),
    }
    for name in ("masked_true", "matched_shuffle", "random_init"):
        network = controls[name]
        inner = {}
        if name != "random_init":
            inner["pretrain"] = pretrain(
                network, before, use, name == "matched_shuffle", args.aux_batch
            )
        inner["heldout"] = audit_history(network, before, heldout, args.aux_batch)
        report["models"][name] = inner
        print(json.dumps({"phase": "pretrain", "arm": name, **inner}), flush=True)
    del before
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "aux-results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    if args.aux_only:
        return

    metadata, history, user, candidates = read_slates()
    fit = np.flatnonzero(metadata["timestamp"].to_numpy() <= FIT_END)
    check = np.flatnonzero(metadata["timestamp"].to_numpy() > FIT_END)
    scores = {}
    for name, network in controls.items():
        print(json.dumps({"phase": "randomized", "arm": name}), flush=True)
        report["models"][name]["adapt_losses"] = adapt(
            network, history, user, candidates, fit, args.slate_batch, args.epochs
        )
        scores[name] = score(
            network, history, user, candidates, check, args.slate_batch
        )
    report["rank_metrics"] = compare(metadata, check, scores)
    (args.output / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {name: value["ndcg"] for name, value in report["rank_metrics"].items()}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

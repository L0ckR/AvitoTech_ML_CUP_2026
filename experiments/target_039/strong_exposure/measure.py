"""Test whether unlabeled production slates teach transferable user-item affinity."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F

from experiments.target_039.retrieval import measure as common

ITEM_INDEX = "item_id__embedding_idx"
HISTORY_INDEX = "history__item_id__embedding_idx"
HISTORY_ITEM = "history__item_id"
ITEM_COLUMNS = ("item_id", ITEM_INDEX, "category_id")
SOURCE_PARTS = (2, 21, 79, 99, 118)
SEED = 822
BATCH = 1024


def read_feeds(paths, *, production):
    columns = (
        *common.KEYS, ITEM_INDEX, "category_id", "user_id", "user_embedding", "timestamp",
        "pos" if production else "target", HISTORY_INDEX, HISTORY_ITEM,
    )
    return (pl.read_parquet(paths, columns=columns)
            .with_columns(pl.col(HISTORY_INDEX, HISTORY_ITEM).list.head(64)).sort("feed_id"))


def profiles(feeds, vectors):
    user = common.unit(feeds["user_embedding"].list.to_array(128).to_numpy().astype(np.float32))
    history = np.empty_like(user)
    for offset in range(0, len(feeds), BATCH):
        block = feeds.slice(offset, BATCH)
        index = common.padded(block, HISTORY_INDEX, 64)
        items = common.padded(block, HISTORY_ITEM, 64)
        history[offset:offset + len(block)] = common.unit(common.item_vectors(index, items, vectors).sum(1))
    return np.stack((user, history), axis=1)


def sampled_production(paths, vectors, seed):
    feeds = read_feeds(paths, production=True)
    rng = np.random.default_rng(seed)
    profile = profiles(feeds, vectors)
    rows = []
    names = (*ITEM_COLUMNS, "pos", "timestamp", "user_id")
    for feed_row, (items, indexes, categories, positions, timestamp, user_id) in enumerate(feeds.select(names).iter_rows()):
        sample = rng.choice(len(items), size=min(12, len(items)), replace=False)
        positions = np.asarray(positions)
        time_bucket = timestamp // 86_400
        size_bucket = np.searchsorted([51, 120], len(items), side="right")
        position_bucket = positions[sample] * 4 // (positions.max() + 1)
        rows.append(np.column_stack((
            np.asarray(items)[sample], np.asarray(indexes)[sample], np.asarray(categories)[sample],
            np.full(len(sample), feed_row), np.full(len(sample), user_id), position_bucket,
            np.full(len(sample), time_bucket), np.full(len(sample), size_bucket),
        )))
    candidates = np.concatenate(rows)
    candidates = candidates[(candidates[:, 0] > 0) & (candidates[:, 1] >= 0)]
    strata = candidates[:, [2, 5, 6, 7]]
    order = np.lexsort((rng.random(len(strata)), *strata.T))
    cuts = np.r_[0, np.flatnonzero(np.any(strata[order][1:] != strata[order][:-1], axis=1)) + 1, len(order)]
    paired = np.roll(order, 1)
    paired[cuts[:-1]] = order[cuts[1:] - 1]
    np.testing.assert_array_equal(strata[order], strata[paired])
    same_id = (candidates[order, 4] > 0) & (candidates[order, 4] == candidates[paired, 4])
    keep = (candidates[order, 3] != candidates[paired, 3]) & ~same_id
    real, swapped = candidates[order[keep]], candidates[paired[keep]]
    if len(real) < 1_000:
        raise ValueError("Too few matched pairs in the requested production shards")
    return (torch.from_numpy(common.item_vectors(real[:, 1], real[:, 0], vectors)),
            torch.from_numpy(profile), torch.from_numpy(real[:, 3]),
            torch.from_numpy(swapped[:, 3]), len(feeds))


class Affinity(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(128 * 5, 128), nn.LayerNorm(128), nn.GELU(),
            nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1),
        )

    def forward(self, item, profile):
        user, history = profile.unbind(1)
        return self.net(torch.cat((item, user, history, item * user, item * history), dim=-1)).squeeze(-1)


def train(data, *, shuffle_targets):
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    control = torch.Generator().manual_seed(SEED + 1)
    net = Affinity()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
    item, profiles_, preferred, other, _ = data
    signs = 2 * torch.randint(0, 2, (len(item),), generator=control) - 1
    log = []
    for epoch in range(3):
        total = 0.0
        for batch in torch.randperm(len(item), generator=rng).split(BATCH):
            margin = net(item[batch], profiles_[preferred[batch]]) - net(item[batch], profiles_[other[batch]])
            weight = signs[batch] if shuffle_targets else 1
            loss = F.softplus(-margin * weight).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        log.append(total / len(item))
        print(json.dumps({"shuffled_targets": shuffle_targets, "epoch": epoch + 1, "loss": log[-1]}), flush=True)
    return net.eval(), log


@torch.inference_mode()
def verify_source(net, data):
    item, profiles_, preferred, other, _ = data
    counts = 0.0
    for batch in torch.arange(len(item)).split(BATCH):
        margin = net(item[batch], profiles_[preferred[batch]]) - net(item[batch], profiles_[other[batch]])
        counts += (margin > 0).sum().item() + 0.5 * (margin == 0).sum().item()
    return counts / len(item)


@torch.inference_mode()
def validation_features(nets, root):
    feeds = read_feeds(sorted((root / "impressions").glob("*.parquet")), production=False)
    vectors = common.load_vectors(root)
    users = torch.from_numpy(profiles(feeds, vectors))
    n = feeds["item_id"].list.len().to_numpy()
    row = torch.from_numpy(np.repeat(np.arange(len(feeds)), n))
    frame = feeds.select(*common.KEYS, ITEM_INDEX, "timestamp", "user_id", "target").explode("item_id", ITEM_INDEX, "target")
    items = torch.from_numpy(common.item_vectors(frame[ITEM_INDEX], frame["item_id"], vectors))
    values = []
    for batch in torch.arange(len(items)).split(BATCH):
        profile = users[row[batch]]
        item = items[batch]
        cosine = (profile * item[:, None]).sum(dim=-1)
        values.append(torch.column_stack((cosine, *(net(item, profile) for net in nets))))
    features = torch.cat(values).numpy()
    return frame.with_columns(*(pl.Series(key, features[:, i]) for i, key in enumerate(("user", "history", "real", "shuffled")))).sort(common.KEYS)


def evaluate(frame):
    features = ("user", "history", "real", "shuffled")
    fit = frame.filter(pl.col("timestamp") <= common.FIT_END)
    evaluation = frame.filter(pl.col("timestamp") > common.FIT_END)
    train_x, _, starts, lengths = common.design(fit, True, features)
    x, r02, val_starts, _ = common.design(evaluation, False, features)
    feed, item, target, time, user = (evaluation[key].to_numpy() for key in (*common.KEYS, "target", "timestamp", "user_id"))
    clusters = np.where(user[val_starts] > 0, user[val_starts], -feed[val_starts].astype(np.int64) - 1)
    early = time[val_starts] <= common.TUNE_END
    base = list(range(7))
    scores = {"r02": r02, "real_only": evaluation["real"].to_numpy(), "shuffled_only": evaluation["shuffled"].to_numpy()}
    for name, columns in (("cosine", base), ("real", base + [7]), ("shuffled", base + [8])):
        weights = common.fit_logit(train_x[:, columns], starts, lengths, fit["target"].to_numpy())
        scores[name] = x[:, columns] @ weights
    np.testing.assert_array_equal(common.ordinal(feed, item, r02),
                                  pl.read_parquet(common.R02 / "ensemble-validation.parquet").sort(common.KEYS)["score"])
    ndcg = {name: common.per_feed_ndcg(feed, target, common.ordinal(feed, item, v))[1] for name, v in scores.items()}
    return {
        name: {"ndcg": {key: float(value[mask].mean()) for key, value in ndcg.items()},
               "comparisons": {key: common.paired_statistics((ndcg["real"] - ndcg[key])[mask], clusters[mask])
                               for key in ("r02", "cosine", "shuffled")}}
        for name, mask in (("tuning", early), ("late", ~early))
    }


def main(args):
    torch.set_num_threads(args.threads)
    impressions = args.production / "impressions"
    paths = [list(impressions.glob(f"part-{part:05d}-*.parquet")) for part in SOURCE_PARTS]
    if any(len(part) != 1 for part in paths):
        raise ValueError("Expected exactly one file for each of the five fixed production shards")
    source = [part[0] for part in paths]
    vectors = common.load_vectors(args.production / "item_embeddings")
    fitting = sampled_production(source[:-1], vectors, SEED)
    heldout = sampled_production(source[-1:], vectors, SEED + 2)
    real, train_real = train(fitting, shuffle_targets=False)
    shuffled, train_control = train(fitting, shuffle_targets=True)
    result = {
        "production_shards": [p.name for p in source],
        "matched_fit_rows": len(fitting[0]), "matched_heldout_rows": len(heldout[0]),
        "fit_feeds_before_filtering": fitting[-1], "heldout_feeds_before_filtering": heldout[-1],
        "real_losses": train_real, "shuffled_losses": train_control,
        "heldout_pair_accuracy": {name: verify_source(net, heldout) for name, net in (("real", real), ("shuffled", shuffled))},
        "randomized": evaluate(validation_features((real, shuffled), args.validation)),
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--production", type=Path, default=common.TRAIN)
    cli.add_argument("--validation", type=Path, default=common.VAL)
    cli.add_argument("--threads", type=int, default=5)
    main(cli.parse_args())

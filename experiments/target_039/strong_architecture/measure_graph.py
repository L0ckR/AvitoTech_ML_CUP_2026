"""Train matched short-slate local-neighbor and random-neighbor graph rankers."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.special import ndtri
from torch import nn

from experiments.neural_fulltrain_20261117.compare import (
    KEYS, SEEDS, digest, ordinal, paired_bootstrap, per_feed_ndcg,
)
from neural_model import ranking_loss

HERE = Path(__file__).resolve().parent
RAW = Path("/tmp/avito-model-plan/real_val")
FEATURES = Path("/tmp/avito-ml-cup-2026/prep-r01-output/features/val")
R02 = Path("/tmp/avito-fulltrain/results/train-r02")
OOF = Path("/tmp/avito-fulltrain/hypothesis-results/hypotheses-r02/h1")
FIT_END, TUNE_END = 1790110848, 1790233728
SEED, EPOCHS, BATCH = 666, 6, 64
WIDTH, MAX_SLATE, DEGREE = 64, 50, 6
FIELDS = (
    "embedding_cosine", "history_cosine_max", "history_cosine_mean",
    "history_category_id_count", "history_category_id_recency", "feed_category_count",
    *(f"f{i}_feed_rank" for i in range(1, 6)),
    *(f"f{i}_feed_diff" for i in range(1, 6)),
)


def neighbor_edges(vectors, categories, anchors, rng=None):
    cosine = vectors @ vectors.T
    distance_order = cosine.copy() if rng is None else rng.random(cosine.shape)
    np.fill_diagonal(distance_order, -np.inf)
    degree = min(len(vectors) - 1, DEGREE)
    neighbors = np.argsort(-distance_order, axis=1, kind="stable")[:, :degree]
    if not (neighbors != np.arange(len(vectors))[:, None]).all():
        raise ValueError("Self-loop in candidate-neighbor graph")
    edge = np.stack(
        (np.take_along_axis(cosine, neighbors, axis=1),
         categories[neighbors] == categories[:, None],
         anchors[neighbors] - anchors[:, None]),
        axis=-1,
    )
    return neighbors, edge


def data():
    files = sorted((RAW / "impressions").glob("*.parquet"))
    scan = pl.scan_parquet(files).filter(pl.col("item_id").list.len() <= MAX_SLATE)
    frame = scan.select(
        "feed_id", "user_id", "timestamp", "item_id", "target", "category_id", "item_id__embedding_idx",
    ).explode("item_id", "target", "category_id", "item_id__embedding_idx").sort(KEYS).collect()
    prepared = (
        pl.scan_parquet(sorted(FEATURES.glob("*.parquet"))).filter(pl.col("feed_size") <= MAX_SLATE)
        .select(*KEYS, "target", *FIELDS).sort(KEYS).collect()
    )
    if not frame.select(*KEYS, "target").equals(prepared.select(*KEYS, "target")):
        raise ValueError("Candidate features differ from the exact raw short-feed keys and labels")
    feed, item = (frame[key].to_numpy() for key in KEYS)
    y = frame["target"].to_numpy()
    ids, starts, lengths = np.unique(feed, return_index=True, return_counts=True)
    times = frame["timestamp"].to_numpy()
    fitted = times <= FIT_END
    early = (times > FIT_END) & (times <= TUNE_END)
    late = times > TUNE_END
    n = len(frame)
    base_rank = np.empty(n, dtype=np.float32)
    seed_geometry = np.empty((n, len(SEEDS)), dtype=np.float32)
    assets = {}
    for split, mask in (("fit", fitted), ("holdout", ~fitted)):
        keys = frame.filter(mask).select(*KEYS, "target")
        counts = np.repeat(lengths, lengths)[mask]
        ff, ii = feed[mask], item[mask]
        ranks = []
        for seed in SEEDS:
            path = OOF / f"oof_nn_seed-{seed}.parquet" if split == "fit" else R02 / f"seed-{seed}/validation_predictions.parquet"
            pred = (
                pl.scan_parquet(path).join(keys.select(KEYS).lazy(), on=KEYS, how="semi")
                .select(*KEYS, "target", "score").sort(KEYS).collect()
            )
            if not pred.select(*KEYS, "target").equals(keys) or not pred["score"].is_finite().all():
                raise ValueError(f"OOF/heldout candidate coverage or labels differ in {path}")
            ranks.append(ordinal(ff, ii, pred["score"].to_numpy()))
            assets[f"{split}-{seed}"] = digest(path)
        seed_geometry[mask] = (np.stack(ranks, axis=1) - 0.5) / counts[:, None]
        base_rank[mask] = ordinal(ff, ii, sum(ranks))
    archive = (
        pl.scan_parquet(R02 / "ensemble-validation.parquet")
        .join(frame.filter(~fitted).select(KEYS).lazy(), on=KEYS, how="semi")
        .select(*KEYS, "target", "tuning", "score").sort(KEYS).collect()
    )
    expected = frame.filter(~fitted).with_columns(
        (pl.col("timestamp") <= TUNE_END).alias("tuning")
    ).select(*KEYS, "target", "tuning")
    if not archive.select(*KEYS, "target", "tuning").equals(expected):
        raise ValueError("Holdout comparisons are not the official archived r02 keys")
    np.testing.assert_array_equal(archive["score"], base_rank[~fitted])

    metadata = json.loads((RAW / "data.meta").read_text())
    mem = np.memmap(RAW / "data.memmap", mode="r", dtype=metadata["dtype"],
        shape=tuple(metadata["shape"]), order=metadata.get("order", "C"))
    occurrence = frame["item_id__embedding_idx"].to_numpy()
    if occurrence.min() < -1 or occurrence.max() >= len(mem):
        raise ValueError("Embedding indices outside the official validation table")
    vectors = np.asarray(mem[np.maximum(occurrence, 0)], dtype=np.float32)
    vectors[occurrence < 0] = 0
    magnitudes = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors /= np.maximum(magnitudes, 1e-9)
    features = np.column_stack((prepared.select(FIELDS).to_numpy(), seed_geometry, np.log1p(magnitudes))).astype(np.float32)
    features[~np.isfinite(features)] = 0
    mean = features[fitted].mean(0)
    sd = features[fitted].std(0).clip(1e-5)
    features = ((features - mean) / sd).clip(-8, 8)
    full_features = np.column_stack((features, vectors * np.sqrt(vectors.shape[1]))).astype(np.float32)
    anchor = ndtri((base_rank - 0.5) / np.repeat(lengths, lengths)).astype(np.float32)
    categories = frame["category_id"].to_numpy().astype(np.int64)
    group = np.repeat(np.arange(len(ids)), lengths)
    pos = np.arange(n) - np.repeat(starts, lengths)
    arrays = {
        "x": np.zeros((len(ids), MAX_SLATE, full_features.shape[1]), dtype=np.float32),
        "category": np.zeros((len(ids), MAX_SLATE), dtype=np.int64),
        "anchor": np.zeros((len(ids), MAX_SLATE), dtype=np.float32),
        "y": np.zeros((len(ids), MAX_SLATE), dtype=np.float32),
        "padding": np.ones((len(ids), MAX_SLATE), dtype=bool),
    }
    for key, value in (("x", full_features), ("category", categories), ("anchor", anchor), ("y", y)):
        arrays[key][group, pos] = value
    arrays["padding"][group, pos] = False

    networks = {}
    for name in ("geometry", "random"):
        ptr = np.zeros((len(ids), MAX_SLATE, DEGREE), dtype=np.int64)
        edg = np.zeros((len(ids), MAX_SLATE, DEGREE, 3), dtype=np.float32)
        allowed = np.zeros((len(ids), MAX_SLATE, DEGREE), dtype=bool)
        generator = np.random.default_rng(SEED + 90)
        for f, (i, length) in enumerate(zip(starts, lengths)):
            end = i + length
            chosen, edge = neighbor_edges(
                vectors[i:end], categories[i:end], anchor[i:end],
                rng=None if name == "geometry" else generator,
            )
            num = chosen.shape[1]
            ptr[f, :length, :num] = chosen
            edg[f, :length, :num] = edge
            allowed[f, :length, :num] = True
        networks[name] = {"ptr": torch.from_numpy(ptr), "edge": torch.from_numpy(edg),
                           "allowed": torch.from_numpy(allowed)}
    np.testing.assert_array_equal(networks["geometry"]["allowed"], networks["random"]["allowed"])
    users = frame["user_id"].to_numpy()[starts]
    descriptor = {
        "feed": feed, "item": item, "y": y, "base": base_rank, "row_group": group, "position": pos,
        "units": np.where(users > 0, users, -ids.astype(np.int64) - 1),
        "early": early[starts], "late": late[starts], "fit": fitted[starts], "ids": ids,
    }
    coverage = {
        "feeds": {name: int(descriptor[name].sum()) for name in ("fit", "early", "late")},
        "candidate_rows": len(frame), "raw_embedding_rows_present": int((occurrence >= 0).sum()),
        "since_short_graph_is_complete_at_n_le7": int((lengths <= 7).sum()),
        "mean_cosine_by_graph": {
            key: float(graph["edge"][..., 0][graph["allowed"]].mean())
            for key, graph in networks.items()
        },
        "score_artifact_sha256": assets,
    }
    return {key: torch.from_numpy(value) for key, value in arrays.items()}, networks, descriptor, coverage


class GraphReadout(nn.Module):
    def __init__(self, numerics):
        super().__init__()
        self.category = nn.Embedding(128, 12, padding_idx=0)
        self.item = nn.Sequential(nn.Linear(numerics + 12, WIDTH), nn.LayerNorm(WIDTH), nn.GELU())
        self.message = nn.Sequential(nn.Linear(2 * WIDTH + 3, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH + 1))
        self.output = nn.Sequential(nn.Linear(2 * WIDTH, WIDTH), nn.GELU(), nn.Dropout(0.05), nn.Linear(WIDTH, 1))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, x, category, anchor, ptr, edge, allowed):
        node = self.item(torch.cat((x, self.category(category)), dim=-1))
        prox = node[torch.arange(len(node))[:, None, None], ptr]
        root = node[:, :, None, :].expand_as(prox)
        joint = self.message(torch.cat((root, prox - root, edge), dim=-1))
        attention = torch.softmax(joint[..., -1].masked_fill(~allowed, -1e4), dim=-1)
        message = (joint[..., :-1] * attention[..., None]).sum(dim=2)
        residual = self.output(torch.cat((node, message), dim=-1)).squeeze(-1)
        return anchor + 2 * residual.tanh()


def train(common, graph, meta):
    torch.manual_seed(SEED)
    model = GraphReadout(common["x"].shape[-1])
    parameters = sum(part.numel() for part in model.parameters())
    train_rows = np.flatnonzero(meta["fit"])
    selected = np.flatnonzero(~meta["fit"])
    all_inputs = {**common, **graph}

    def batch(rows):
        tensors = {k: a[rows] for k, a in all_inputs.items()}
        y, padding = tensors.pop("y"), tensors.pop("padding")
        return tensors, y, padding

    with torch.inference_mode():
        model.eval()
        x, _, mask = batch(selected[:BATCH])
        before = model(**x)
        torch.testing.assert_close(before[~mask], x["anchor"][~mask], atol=0, rtol=0)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.02)
    order = np.random.default_rng(SEED)
    order_hash = hashlib.sha256()
    trace = []
    for _ in range(EPOCHS):
        shuffle = order.permutation(train_rows)
        order_hash.update(meta["ids"][shuffle].tobytes())
        observed = 0.0
        for i in range(0, len(shuffle), BATCH):
            coords = shuffle[i:i + BATCH]
            x, y, padding = batch(coords)
            optimizer.zero_grad(set_to_none=True)
            loss = ranking_loss(model(**x), y, padding, kind="listnet")
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite graph ListNet")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()
            observed += float(loss.detach()) * len(coords)
        trace.append(observed / len(shuffle))
        print(json.dumps({"epoch": len(trace), "train_listnet": trace[-1]}), flush=True)
    model.eval()
    logits = torch.zeros_like(common["anchor"])
    with torch.inference_mode():
        for i in range(0, len(selected), BATCH):
            coords = selected[i:i + BATCH]
            x, _, _ = batch(coords)
            logits[coords] = model(**x)
    target = ~meta["fit"][meta["row_group"]]
    row_group, position = (meta[key][target] for key in ("row_group", "position"))
    return logits[row_group, position].numpy(), {
        "epochs": EPOCHS, "train_feeds": len(train_rows), "parameters": parameters,
        "attempted_updates": ((len(train_rows) + BATCH - 1) // BATCH) * EPOCHS,
        "fit_order_sha256": order_hash.hexdigest(), "train_listnet": trace,
        "warm_rank_logits_exact": True,
    }


def evaluate(meta, results):
    row_mask = ~meta["fit"][meta["row_group"]]
    feed, item, y, base = (meta[key][row_mask] for key in ("feed", "item", "y", "base"))
    reference, starts, length = np.unique(feed, return_index=True, return_counts=True)
    ids = meta["ids"][~meta["fit"]]
    np.testing.assert_array_equal(ids, reference)
    summary = {}
    rank = {"r02": base, **{key: ordinal(feed, item, val) for key, val in results.items()}}
    metrics = {}
    for name, value in rank.items():
        metrics[name] = {
            "ndcg": per_feed_ndcg(feed, y, value)[1],
            "hit1": np.maximum.reduceat(y * (value == np.repeat(length, length)), starts),
            "hit3": np.maximum.reduceat(y * (value >= np.repeat(length, length) - 2), starts),
        }
    for wave in ("early", "late"):
        mask = meta[wave][~meta["fit"]]
        out = {"means": {name: {metric: float(values[mask].mean()) for metric, values in table.items()}
                        for name, table in metrics.items()}, "pairs": {}}
        units = meta["units"][meta[wave]]
        for child, main in (("geometry", "random"), ("geometry", "r02"), ("random", "r02")):
            out["pairs"][f"{child}_vs_{main}"] = {
                metric: paired_bootstrap((metrics[child][metric] - metrics[main][metric])[mask], units)
                for metric in ("ndcg", "hit1", "hit3")
            }
        summary[wave] = out
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=HERE / "graph-results.json")
    cli.add_argument("--threads", type=int, default=6)
    args = cli.parse_args()
    start = time.monotonic()
    torch.set_num_threads(args.threads)
    common, graphs, meta, coverage = data()
    print(json.dumps({"coverage": coverage}), flush=True)
    score, arms = {}, {}
    for name in ("random", "geometry"):
        print(json.dumps({"fitting": name}), flush=True)
        score[name], arms[name] = train(common, graphs[name], meta)
    if arms["random"]["fit_order_sha256"] != arms["geometry"]["fit_order_sha256"]:
        raise ValueError("The matched arms must encounter equal feeds in the same order")
    report = {
        "state": "completed", "protocol_sha256": digest(HERE / "protocol.json"),
        "coverage": coverage, "arms": arms, "evaluation": evaluate(meta, score),
        "runtime_seconds": time.monotonic() - start,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["evaluation"]), flush=True)


if __name__ == "__main__":
    main()

"""Score each randomized slate at fixed candidate features under matched past contexts."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from neural_data import FeedData, collate_feeds
from neural_model import HistoryRanker
from experiments.target_039.retrieval.measure import TRAIN, VAL, load_vectors
from experiments.target_039.randomized_refit.replay import sha

PREPARED = Path("/tmp/avito-ml-cup-2026/prep-r01-output/features/val")
PRIOR = Path("/tmp/avito-coverage-delta-data/priors/item_priors.parquet")
PRIOR_SHA = "8196fe48d75732ddf907925ce04c15af8fcd2716d2905d8923affb5e7816fee2"
CHECKPOINT = Path("/tmp/avito-fulltrain/results/train-r02/seed-666/pretrained.pt")
CHECKPOINT_SHA = "894455fd3bf6ba44fa7b86ba4db5e68c64e48be8c459b95f45d898977042fdc3"
HISTORY = ("history__category_id", "history__event_type", "history__event_source")
VEC_IDX = "history__item_id__embedding_idx"
DONORS = 3


def read_contexts(path):
    return pl.scan_parquet(sorted((path / "impressions").glob("*.parquet"))).select(
        "feed_id", "user_id", "timestamp", "user_embedding", *HISTORY, VEC_IDX,
    )


def context_groups(frame):
    values = frame["user_embedding"].to_numpy().tolist()
    user_vectors = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(user_vectors, axis=1, keepdims=True)
    unit = user_vectors / np.maximum(norms, 1e-9)
    groups = defaultdict(list)
    for i, categories in enumerate(frame[HISTORY[0]].to_list()):
        # Use the most common known category in the first 32 events.
        keys = np.asarray(categories[:32], dtype=np.int64)
        known = keys[keys > 0]
        main = int(np.bincount(known).argmax()) if len(known) else 0
        length = int(np.searchsorted((1, 9, 33, 97, 193), len(categories), side="right"))
        groups[main, length].append(i)
    return groups, unit, norms[:, 0] > 0


def match(donors, queries):
    bank_groups, bank_unit, bank_nonzero = context_groups(donors)
    query_groups, query_unit, query_nonzero = context_groups(queries)
    result = np.full((len(queries), DONORS), -1, dtype=np.int32)
    similarity = np.full((len(queries), DONORS), np.nan, dtype=np.float32)
    for group, indices in query_groups.items():
        bank = np.asarray(bank_groups.get(group, ()), dtype=np.int32)
        if len(bank):
            bank = bank[bank_nonzero[bank]]
        if len(bank) < DONORS:
            continue
        rows = np.asarray(indices, dtype=np.int32)
        rows = rows[query_nonzero[rows]]
        for start in range(0, len(rows), 128):
            chunk = rows[start:start + 128]
            cosines = query_unit[chunk] @ bank_unit[bank].T
            nearest = np.argpartition(-cosines, DONORS - 1, axis=1)[:, :DONORS]
            hits = np.take_along_axis(cosines, nearest, axis=1)
            order = np.lexsort((bank[nearest], -hits), axis=1)
            result[chunk] = bank[np.take_along_axis(nearest, order, axis=1)]
            similarity[chunk] = np.take_along_axis(hits, order, axis=1)
    return result, similarity


def available_contexts(queries):
    raw = read_contexts(TRAIN).filter(
        (pl.col("user_id") > 0) & ~pl.col("user_id").is_in(queries["user_id"].unique().implode())
    ).sort("timestamp", "feed_id").unique("user_id", keep="first", maintain_order=True).collect()
    if raw["timestamp"].max() >= queries["timestamp"].min() or raw["user_id"].n_unique() != len(raw):
        raise ValueError("Donor contexts must come from preceding production and different known users")
    return raw


def materialize(raw, selected):
    vectors = load_vectors(TRAIN)
    unique = np.unique(selected[selected >= 0])
    cache = {}
    fields = ["user_embedding", VEC_IDX, *HISTORY]
    for donor, (user, idx, *tags) in zip(unique, raw[unique].select(fields).iter_rows()):
        idx = np.asarray(idx, dtype=np.int64)
        if (idx < -1).any() or (idx >= len(vectors)).any():
            raise ValueError("Donor vector index is outside the training table")
        values = np.array(vectors[idx.clip(min=0)], copy=True)
        values[idx < 0] = 0
        cache[int(donor)] = {
            "user_embedding": torch.tensor(user, dtype=torch.float32),
            "history_embeddings": torch.from_numpy(values),
            **{f"history_{k}": torch.tensor(v, dtype=torch.int64)
               for k, v in zip(("category", "type", "source"), tags)},
        }
    return cache


def all_views(model, data, donors, chosen, mode, max_feeds):
    active = min(len(data), max_feeds or len(data))

    def get(index):
        factual = data[index]
        donor = -1 if mode == 0 else chosen[index, mode - 1]
        if donor < 0:
            return factual
        context = donors[int(donor)]
        return {**factual, **{**context, "history_embeddings": context["history_embeddings"].float()}}

    totals = []
    with torch.inference_mode():
        for batch in DataLoader(range(active), batch_size=32, num_workers=0, shuffle=False,
                                collate_fn=lambda ids: collate_feeds([get(i) for i in ids])):
            score = model(batch)[~batch["candidate_padding"]]
            if not torch.isfinite(score).all():
                raise FloatingPointError("Invalid context score")
            totals.append(score.numpy())
    return np.concatenate(totals)


def run(output, threads, max_feeds):
    torch.set_num_threads(threads)
    torch.set_float32_matmul_precision("highest")
    if sha(CHECKPOINT) != CHECKPOINT_SHA or sha(PRIOR) != PRIOR_SHA:
        raise ValueError("Exact original r02 and canonical feature pipeline required")
    anchor = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    data = FeedData(VAL, history_limit=anchor["model_params"]["history_limit"], features=PREPARED,
                    feature_names=anchor["feature_names"], prior_table=PRIOR)
    data.set_normalization(anchor["normalization"])
    model = HistoryRanker(**anchor["model_params"]).eval()
    model.load_state_dict(anchor["state_dict"], strict=True)
    queries = read_contexts(VAL).sort("timestamp", "feed_id").collect()
    if not data.feeds.equals(queries.select(data.feeds.columns)):
        raise ValueError("Randomized contexts and candidate rows do not align")
    raw = available_contexts(queries)
    chosen, alignment = match(raw, queries)
    if max_feeds:
        chosen, alignment = chosen[:max_feeds], alignment[:max_feeds]
    active = (chosen >= 0).all(axis=1)
    if not np.array_equal(active, (chosen >= 0).any(axis=1)):
        raise ValueError("Donor support must be the same in all views")
    if not active.any():
        raise ValueError("No matching production donor contexts")
    contexts = materialize(raw, chosen)
    manifest = {
        "checkpoint_sha256": CHECKPOINT_SHA, "prior_sha256": PRIOR_SHA,
        "production_shards": len(list((TRAIN / "impressions").glob("*.parquet"))),
        "production_distinct_known_users": len(raw),
        "production_max_timestamp": int(raw["timestamp"].max()),
        "randomized_min_timestamp": int(queries["timestamp"].min()),
        "scored_feeds": len(chosen), "scored_rows": int(data.offsets[len(chosen)]),
        "donors_per_active_feed": DONORS, "active_feeds": int(active.sum()),
        "unique_donor_contexts": len(contexts),
        "donor_user_cosine_p10_p50_p90": np.quantile(alignment[active], (0.10, 0.5, 0.90)).tolist(),
    }
    print(json.dumps(manifest), flush=True)
    output.mkdir(parents=True, exist_ok=False)
    values = {}
    for i, name in enumerate(("factual", *(f"donor_{k + 1}" for k in range(DONORS)))):
        start = monotonic()
        values[name] = all_views(model, data, contexts, chosen, i, max_feeds)
        print(f"{name} scored {len(values[name]):,} rows in {monotonic() - start:.2f}s", flush=True)
    rows = int(data.offsets[len(chosen)])
    scores = data.keys.head(rows).with_columns(
        pl.Series("target", data.targets[:rows].numpy().astype(np.int8)),
        pl.Series("active", np.repeat(active, np.diff(data.offsets[:len(chosen) + 1]))),
        *(pl.Series(name, value) for name, value in values.items()),
    ).sort("feed_id", "item_id")
    if scores.select(pl.struct("feed_id", "item_id").n_unique()).item() != rows:
        raise ValueError("Randomized candidate keys must be complete and unique")
    scores.write_parquet(output / "views.parquet", compression="zstd")
    manifest["views_sha256"] = sha(output / "views.parquet")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--max-feeds", type=int, default=0)
    args = parser.parse_args()
    run(args.output, args.threads, args.max_feeds)

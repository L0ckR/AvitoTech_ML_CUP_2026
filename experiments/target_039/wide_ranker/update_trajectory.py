"""Check first-step LR calibration over an independent 32-update width trajectory."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from experiments.neural_fulltrain_20261117.compare import ordinal, per_feed_ndcg
from experiments.target_039.production_coverage.full_run import BOUNDS, SynchronizedSteps, randomized_data, update_counter
from experiments.target_039.production_coverage.plan import INVENTORY, PREPARED, RAW
from experiments.target_039.wide_ranker import grow_checkpoint as growth
from experiments.target_039.wide_ranker.train_pair import P_LEARNING_RATE, SEEDS, SYMMETRY_BREAK, load_original, schedule_hash
from experiments.target_039.wide_ranker.update_scale import (
    PRIOR_MAP, RANDOMIZED, REFERENCE, compare_updates, sample_feeds, score, update_metrics,
)
from neural_data import FeedData, collate_feeds
from neural_train import TUNE_END

SEED = 20261151
BATCH = 8
STEPS = (1, 8, 16, 32)
RATES = {"narrow": P_LEARNING_RATE, "wide": P_LEARNING_RATE, "wide_scaled": P_LEARNING_RATE * .55}
FIRST_STEP = Path(__file__).with_name("update-scale.json")


def probe_data(data, held, previous, rng):
    earlier_probes = [feed for values in previous["probe_feeds"].values() for feed in values]
    eligible = np.isin(np.arange(len(data)), held) & (data.feeds["timestamp"].to_numpy() > TUNE_END)
    eligible &= ~np.isin(data.feeds["feed_id"].to_numpy(), earlier_probes)
    chosen = sample_feeds(np.diff(data.offsets), eligible, (6, 6, 6), rng)
    widths = np.diff(data.offsets)[chosen]
    batches = []
    for start in range(0, len(chosen), 6):
        batch = collate_feeds([data[int(index)] for index in chosen[start:start + 6]])
        del batch["target"]
        batches.append(batch)
    rows = np.concatenate([np.arange(data.offsets[i], data.offsets[i + 1]) for i in chosen])
    feed, item = (data.keys[key].to_numpy()[rows] for key in ("feed_id", "item_id"))
    labels = data.targets.numpy()[rows].astype(np.int8, copy=False)
    if (len(rows) != widths.sum() or not np.array_equal(feed, np.repeat(data.feeds[chosen]["feed_id"].to_numpy(), widths))
            or not np.isin(labels, (0, 1)).all()):
        raise ValueError("Probe keys or descriptive labels are misaligned")
    return (chosen, widths, batches), (feed, item, labels)


def production_batches(anchor, prior, excluded_users, previous, rng):
    checked = json.loads(INVENTORY.read_text())
    overrides = json.loads(PRIOR_MAP.read_text())["overrides"]
    preceding = {entry["shard"] for entry in previous["training_batches"]}
    names = [path for path in sorted(RAW.glob("*.parquet"))
             if path.name in checked and path.name not in preceding and path.name not in overrides
             and (PREPARED / path.name).is_file()]
    if len(names) < 4:
        raise ValueError("Need four unused verified production shards with default priors")
    records, rows, ids, widths = [], [], [], []
    with TemporaryDirectory(prefix="avito-width-trajectory-") as work:
        for choice in rng.choice(len(names), 4, replace=False):
            path = names[int(choice)]
            raw = pl.scan_parquet(path)
            meta = (
                raw.select("feed_id", "timestamp", "user_id", pl.col("item_id").list.len().alias("width"))
                .sort("timestamp", "feed_id").collect()
            )
            user = meta["user_id"].to_numpy()
            available = (user <= 0) | ~np.isin(user, excluded_users)
            selects = sample_feeds(meta["width"].to_numpy(), available, (24, 24, 16), rng)
            chosen = meta[selects]
            keep = chosen.select("feed_id").lazy()
            part = Path(work) / path.name
            raw.join(keep, on="feed_id", how="semi").sink_parquet(part)
            numeric = pl.scan_parquet(PREPARED / path.name).join(keep, on="feed_id", how="semi").collect()
            data = FeedData(RAW.parent, files=[part], features=numeric, prior_table=prior,
                            feature_names=anchor["feature_names"], history_limit=anchor["model_params"]["history_limit"])
            data.set_normalization(anchor["normalization"])
            feed_ids = data.feeds["feed_id"].to_numpy()
            np.testing.assert_array_equal(np.sort(feed_ids), np.sort(chosen["feed_id"].to_numpy()))
            rows.extend(data[i] for i in range(len(data)))
            ids.extend(feed_ids.tolist())
            widths.extend(np.diff(data.offsets).tolist())
            records.append({
                "basename": path.name, "sha256": growth.digest(path), "declared_crc32": checked[path.name]["crc32"],
                "feeds": len(data), "max_timestamp": int(chosen["timestamp"].max()),
            })
    if len(ids) != STEPS[-1] * BATCH or len(set(ids)) != len(ids):
        raise ValueError("The production trajectory must use a different feed at every visit")
    random_order = rng.permutation(len(ids))
    similar_width = (np.asarray(widths) // 32)[random_order]
    batches = random_order[np.argsort(similar_width, kind="stable")].reshape(-1, BATCH)
    order = batches[rng.permutation(len(batches))]
    collated = [collate_feeds([rows[index] for index in batch]) for batch in order]
    id_batches = np.asarray(ids, dtype=np.int64)[order]
    return collated, {
        "shards": records, "batch_size": BATCH, "feeds": len(ids), "schedule_sha256": schedule_hash(id_batches),
        "feed_ids_by_batch": id_batches.tolist(),
        "candidates": sum(int((~batch["candidate_padding"]).sum()) for batch in collated),
        "positives": sum(int(batch["target"].sum()) for batch in collated),
    }


def ndcg(raw, reference):
    feed, item, label = reference
    return float(per_feed_ndcg(feed, label, ordinal(feed, item, raw))[1].mean())


def follow(seed, checkpoint, position_state, batches, probe, reference):
    wider = growth.grow_checkpoint(checkpoint, SYMMETRY_BREAK, seed)
    models = {arm: growth.build_model(checkpoint if arm == "narrow" else wider) for arm in RATES}
    first = {arm: score(model, probe) for arm, model in models.items()}
    np.testing.assert_allclose(first["narrow"], first["wide"], atol=2e-5, rtol=1e-5)
    np.testing.assert_array_equal(first["wide"], first["wide_scaled"])
    base_ndcg = {arm: ndcg(value, reference) for arm, value in first.items()}
    position = torch.nn.Embedding(len(BOUNDS) + 1, 1)
    position.load_state_dict(position_state, strict=True)
    position.requires_grad_(False)
    frozen = position.weight.detach().clone()
    branches = {}
    for arm, model in models.items():
        parameters = list(model.parameters())
        optimizer = torch.optim.AdamW(parameters, lr=RATES[arm], weight_decay=.01)
        branches[arm] = SimpleNamespace(model=model, optimizer=optimizer, parameters=parameters, position=position)
        model.train()
    trainer = SynchronizedSteps("cpu")
    loss_sum = dict.fromkeys(models, 0.0)
    samples = {}
    for i, batch in enumerate(batches, 1):
        torch.manual_seed(seed * 100_000 + i)
        values = trainer.step(branches, dict.fromkeys(branches, batch))
        for arm, loss in values.items():
            loss_sum[arm] += loss
        if i not in STEPS:
            continue
        updates, measurements = {}, {}
        for arm, model in models.items():
            after = score(model, probe)
            updates[arm], measurements[arm] = update_metrics(first[arm], after, probe[1])
            measurements[arm]["descriptive_ndcg"] = ndcg(after, reference)
            measurements[arm]["mean_train_listnet"] = loss_sum[arm] / i
            model.train()
        samples[str(i)] = {
            "arms": measurements,
            "comparison": {arm: compare_updates(updates["narrow"], updates[arm]) for arm in ("wide", "wide_scaled")},
        }
        print(json.dumps({"seed": seed, "updates": i, **samples[str(i)]["comparison"]}), flush=True)
    applied = {arm: update_counter(branch.optimizer) for arm, branch in branches.items()}
    if trainer.successful != STEPS[-1] or set(applied.values()) != {STEPS[-1]} or not torch.equal(frozen, position.weight):
        raise ValueError("The three variants must complete the same updates with fixed position offsets")
    return {
        "initial_descriptive_ndcg": base_ndcg, "snapshots": samples,
        "applied_updates": applied, "position_frozen": True,
    }


def measure():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    previous = json.loads(FIRST_STEP.read_text())
    prior = RANDOMIZED / "priors/item_priors.parquet"
    if growth.digest(prior) != growth.PRIOR_SHA:
        raise ValueError("Use the original default prior table")
    originals = {seed: load_original(REFERENCE, seed) for seed in SEEDS}
    initial = originals[SEEDS[0]][0]
    rng = np.random.default_rng(SEED)
    real_r, _, held = randomized_data(RANDOMIZED, initial)
    probe, reference = probe_data(real_r, held, previous, rng)
    probe_meta = real_r.feeds[probe[0]]
    batches, roster = production_batches(initial, prior, probe_meta["user_id"].to_numpy(), previous, rng)
    if max(x["max_timestamp"] for x in roster["shards"]) >= probe_meta["timestamp"].min():
        raise ValueError("Production batches must precede the score probes")
    return {
        "state": "completed", "precision": "CPU FP32", "rates": RATES, "production": roster,
        "probe_feeds": probe_meta["feed_id"].to_list(), "probe_candidates": int(probe[1].sum()),
        "prior_sha256": growth.PRIOR_SHA, "source_step_audit_sha256": growth.digest(FIRST_STEP),
        "checkpoints": {
            str(seed): {"source_sha256": sha, "position_archive_sha256": archived,
                        **follow(seed, source, position, batches, probe, reference)}
            for seed, (source, position, sha, archived) in originals.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = measure()
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

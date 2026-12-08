"""Measure first-step AdamW score movement before and after widening r02."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import polars as pl
from scipy.special import logsumexp
import torch

from experiments.target_039.production_coverage.full_run import BOUNDS, SynchronizedSteps, randomized_data, update_counter
from experiments.target_039.production_coverage.plan import INVENTORY, PREPARED, RAW
from experiments.target_039.wide_ranker import grow_checkpoint as growth
from experiments.target_039.wide_ranker.train_pair import P_LEARNING_RATE, SEEDS, SYMMETRY_BREAK, load_original
from neural_data import FeedData, collate_feeds
from neural_train import TUNE_END

SEED = 20261119
PRIOR_MAP = Path("/tmp/avito-fulltrain/results/prepare-r01/prepared/prior-map.json")
REFERENCE = Path("/tmp/avito-fulltrain/results/train-r02")
RANDOMIZED = Path("/tmp/avito-full-refit-canonical-r1iFUP/mirror")
SIZES = ((5, 50), (51, 119), (120, 301))


def sample_feeds(widths, cohort, quotas, rng):
    chosen = []
    for quota, (low, high) in zip(quotas, SIZES, strict=True):
        pool = np.flatnonzero(cohort & (widths >= low) & (widths <= high))
        chosen.extend(rng.choice(pool, quota, replace=False))
    return np.asarray(chosen, dtype=np.int64)


def batches_of_original_production(anchor, prior, probe_users, rng):
    inventory = json.loads(INVENTORY.read_text())
    overrides = json.loads(PRIOR_MAP.read_text())["overrides"]
    eligible = [path for path in sorted(RAW.glob("*.parquet"))
                if path.name in inventory and path.name not in overrides and (PREPARED / path.name).is_file()]
    if len(eligible) < 3:
        raise ValueError("Three original production shards using the exact default priors are required")
    roster, batches = [], []
    with TemporaryDirectory(prefix="width-step-audit-") as temporary:
        for trial, index in enumerate(rng.choice(len(eligible), 3, replace=False)):
            path = eligible[int(index)]
            source = pl.scan_parquet(path)
            meta = (source.select("feed_id", "timestamp", "user_id", pl.col("item_id").list.len().alias("width"))
                    .sort("timestamp", "feed_id").collect())
            usable = ~np.isin(meta["user_id"].to_numpy(), probe_users) | (meta["user_id"].to_numpy() <= 0)
            indices = sample_feeds(meta["width"].to_numpy(), usable, (3, 3, 2), rng)
            visits = meta[indices]
            keep = visits.select("feed_id").lazy()
            selected = Path(temporary) / f"part-{trial}.parquet"
            source.join(keep, on="feed_id", how="semi").sink_parquet(selected)
            features = pl.scan_parquet(PREPARED / path.name).join(keep, on="feed_id", how="semi").collect()
            dataset = FeedData(RAW.parent, files=[selected], features=features, prior_table=prior,
                               feature_names=anchor["feature_names"], history_limit=anchor["model_params"]["history_limit"])
            dataset.set_normalization(anchor["normalization"])
            ids = dataset.feeds["feed_id"].to_numpy()
            np.testing.assert_array_equal(np.sort(ids), np.sort(visits["feed_id"].to_numpy()))
            batch = collate_feeds([dataset[i] for i in range(len(dataset))])
            batches.append(batch)
            roster.append({
                "shard": path.name, "raw_sha256": growth.digest(path), "declared_crc32": inventory[path.name]["crc32"],
                "feed_ids": ids.tolist(), "timestamp_min": int(visits["timestamp"].min()),
                "timestamp_max": int(visits["timestamp"].max()), "feeds": len(ids),
                "candidates": int((~batch["candidate_padding"]).sum()), "positives": int(batch["target"].sum()),
                "max_padded_history": batch["history_padding"].shape[1],
            })
    all_ids = [feed for trial in roster for feed in trial["feed_ids"]]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("Duplicate production fit feed across trials")
    return batches, roster


def probes(data, eligible, held, rng):
    widths = np.diff(data.offsets)
    days = data.feeds["timestamp"].to_numpy()
    cohorts = {}
    for name, pool, quotas in (
        ("calibration", eligible, (4, 4, 4)),
        ("evaluation", held[days[held] > TUNE_END], (6, 6, 6)),
    ):
        chosen = sample_feeds(widths, np.isin(np.arange(len(data)), pool), quotas, rng)
        counts = widths[chosen]
        batches = []
        for i in range(0, len(chosen), 6):
            batch = collate_feeds([data[int(j)] for j in chosen[i:i + 6]])
            del batch["target"]
            batches.append(batch)
        cohorts[name] = (chosen, counts, batches)
    if np.intersect1d(cohorts["calibration"][0], cohorts["evaluation"][0]).size:
        raise ValueError("Calibration and evaluation probes overlap")
    return cohorts


def score(model, probe):
    _, widths, batches = probe
    model.eval()
    with torch.inference_mode():
        joined = torch.cat([model(batch)[~batch["candidate_padding"]] for batch in batches])
    if len(joined) != widths.sum() or not torch.isfinite(joined).all():
        raise ValueError("Invalid score probe coverage")
    return joined.numpy().astype(np.float64)


def step(position_state, states, batch, seed, dropout, rates):
    position = torch.nn.Embedding(len(BOUNDS) + 1, 1)
    position.load_state_dict(position_state, strict=True)
    position.requires_grad_(False)
    branches = {}
    for arm, state in states.items():
        model = growth.build_model(state)
        model.train(dropout)
        params = list(model.parameters())
        optimizer = torch.optim.AdamW(params, lr=rates.get(arm, P_LEARNING_RATE), weight_decay=.01)
        branches[arm] = SimpleNamespace(model=model, optimizer=optimizer, parameters=params, position=position)
    torch.manual_seed(seed)
    updater = SynchronizedSteps("cpu")
    losses = updater.step(branches, dict.fromkeys(branches, batch))
    if updater.successful != 1 or any(update_counter(branch.optimizer) != 1 for branch in branches.values()):
        raise ValueError("The probe requires exactly one common production update")
    return {arm: branch.model for arm, branch in branches.items()}, losses


def centered(scores, sizes):
    starts = np.r_[0, sizes.cumsum()[:-1]]
    mean = np.add.reduceat(scores, starts) / sizes
    return scores - np.repeat(mean, sizes)


def update_metrics(initial, after, widths):
    compare = np.r_[0, widths.cumsum()]
    difference = centered(after - initial, widths)
    kl = []
    changed_first = 0
    order_changes = 0
    for start, end in zip(compare[:-1], compare[1:], strict=True):
        a, b = initial[start:end], after[start:end]
        a_log_prob = a - logsumexp(a)
        b_log_prob = b - logsumexp(b)
        kl.append(float(np.exp(a_log_prob) @ (a_log_prob - b_log_prob)))
        changed_first += int(a.argmax() != b.argmax())
        order_changes += int(np.count_nonzero(np.argsort(-a, kind="stable") != np.argsort(-b, kind="stable")))
    return difference, {
        "centered_logit_rms": float(np.sqrt(np.mean(difference**2))),
        "mean_softmax_kl": float(np.mean(kl)),
        "changed_top1_feeds": changed_first, "changed_rank_slots": order_changes,
    }


def compare_updates(narrow, expanded):
    n_norm, e_norm = map(np.linalg.norm, (narrow, expanded))
    if not n_norm or not e_norm:
        raise ValueError("A score probe did not move")
    return {
        "rms_ratio_to_narrow": float(e_norm / n_norm),
        "direction_cosine_to_narrow": float((narrow @ expanded) / (n_norm * e_norm)),
        "centered_rms_difference_from_narrow": float(np.sqrt(np.mean((narrow - expanded)**2))),
    }


def audit_seed(seed, source, position, train_batches, cohorts):
    states = {"narrow": source, "plain": growth.grow_checkpoint(source),
              "split": growth.grow_checkpoint(source, SYMMETRY_BREAK, seed)}
    initial = {}
    for arm, state in states.items():
        model = growth.build_model(state)
        initial[arm] = {name: score(model, probe) for name, probe in cohorts.items()}
    for arm in ("plain", "split"):
        for name in cohorts:
            np.testing.assert_allclose(initial["narrow"][name], initial[arm][name], atol=2e-5, rtol=1e-5)

    if len(train_batches) != 3:
        raise ValueError("The fixed protocol uses one calibration and two held update trials")
    output = {"dropout_on": [], "dropout_off": []}
    calibrated = None
    for mode in output:
        dropout = mode == "dropout_on"
        for j, batch in enumerate(train_batches):
            trial_seed = seed * 10 + j
            models, losses = step(position, states, batch, trial_seed, dropout=dropout, rates={})
            name = "calibration" if j == 0 else "evaluation"
            probe = cohorts[name]
            updates, measurements = {}, {}
            for arm, model in models.items():
                updates[arm], measurements[arm] = update_metrics(initial[arm][name], score(model, probe), probe[1])
            if dropout and j == 0:
                calibrated = float(np.clip(np.linalg.norm(updates["narrow"]) / np.linalg.norm(updates["split"]), .25, 4.0))
            elif dropout:
                adapted, extra_loss = step(position, {"split": states["split"]}, batch, trial_seed, True,
                                           {"split": P_LEARNING_RATE * calibrated})
                updates["split_scaled"], measurements["split_scaled"] = update_metrics(
                    initial["split"][name], score(adapted["split"], probe), probe[1],
                )
                np.testing.assert_allclose(extra_loss["split"], losses["split"], atol=0, rtol=0)
                losses["split_scaled"] = extra_loss["split"]
            comparison = {arm: compare_updates(updates["narrow"], value) for arm, value in updates.items() if arm != "narrow"}
            output[mode].append({
                "trial": j, "score_probe": name, "loss_listnet": losses, "arms": measurements,
                "comparison": comparison,
            })
    return output | {"split_lr_factor": calibrated}


def audit():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    originals = {seed: load_original(REFERENCE, seed) for seed in SEEDS}
    anchor = originals[SEEDS[0]][0]
    priors = RANDOMIZED / "priors/item_priors.parquet"
    if growth.digest(priors) != growth.PRIOR_SHA:
        raise ValueError("Incorrect prior table")
    randomized, eligible, held = randomized_data(RANDOMIZED, anchor)
    rng = np.random.default_rng(SEED)
    cohorts = probes(randomized, eligible, held, rng)
    selected = np.concatenate([p[0] for p in cohorts.values()])
    protected = randomized.feeds[selected]["user_id"].to_numpy()
    train_batches, roster = batches_of_original_production(anchor, priors, protected, rng)
    if max(x["timestamp_max"] for x in roster) >= int(randomized.feeds[selected]["timestamp"].min()):
        raise ValueError("Production update batches must precede all probe feeds")
    outputs = {}
    for seed, (source, position, source_sha, archive_sha) in originals.items():
        outputs[str(seed)] = {"source_sha256": source_sha, "position_archive_sha256": archive_sha,
                              **audit_seed(seed, source, position, train_batches, cohorts)}
        print(json.dumps({"completed_seed": seed}), flush=True)
    return {
        "state": "completed", "precision": "CPU FP32", "narrow_nominal_lr": P_LEARNING_RATE,
        "prior_sha256": growth.PRIOR_SHA, "training_batches": roster, "seeds": outputs,
        "probe_feeds": {name: randomized.feeds[p[0]]["feed_id"].to_list() for name, p in cohorts.items()},
        "probe_candidate_counts": {name: int(p[1].sum()) for name, p in cohorts.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit()
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

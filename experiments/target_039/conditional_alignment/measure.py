"""Test training-only conditional alignment on cached r02 production features."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize_scalar
from scipy.special import ndtri
import torch
from torch import nn

from experiments.neural_fulltrain_20261117.compare import (
    KEYS, digest, ordinal, paired_bootstrap, per_feed_ndcg,
)
from experiments.target_039.domain_heads.measure import CACHE, FeedLoss, load_part
from experiments.target_039.production_coverage.full_compare import load_reference
from experiments.target_039.response_count.measure import grouped_rows, logprob, sum_in_feeds
from experiments.target_039.retrieval.measure import FIT_END, OOF, R02, SEEDS as R02_SEEDS, VAL, load_scores

ROOT = Path(__file__).resolve().parents[3]
TEACHER = ROOT / "solution/history-neural-fulltrain-r02/seed-666/pretrained.pt"
SID = ROOT / "solution/sid-next-item-20261118/per_feed.parquet"
SEEDS = (666, 42)
BATCH = 64
EPOCHS = 2
ARMS = ("conditional", "shuffled", "labels")


class Student(nn.Module):
    def __init__(self, direction):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 128))
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)
        self.register_buffer("direction", torch.from_numpy(direction))

    def forward(self, hidden, anchor):
        delta = self.body(hidden)
        return anchor + delta @ self.direction, delta


def listnet(raw, target, sizes):
    starts = np.r_[0, sizes.cumsum()[:-1]]
    centered = raw - np.repeat(np.maximum.reduceat(raw, starts), sizes)
    return np.log(np.add.reduceat(np.exp(centered), starts)) - np.add.reduceat(target * centered, starts)


def load_data(cache):
    frame, saved = load_part(cache, "validation")
    sources = [load_part(cache, f"production-{index}")[1] for index in range(3)]
    production = np.concatenate(sources)
    mean = production.mean(axis=0, dtype=np.float64).astype(np.float32)
    spread = production.std(axis=0, dtype=np.float64).astype(np.float32).clip(min=1e-5)
    del sources, production
    stamp = json.loads((cache / "manifest.json").read_text())
    teacher_hash = digest(TEACHER)
    if stamp["anchor_sha256"] != teacher_hash:
        raise ValueError("Cached features must belong to the original production teacher")
    weights = torch.load(TEACHER, map_location="cpu", weights_only=True)["state_dict"]
    direction = (weights["head.6.weight"].flatten().numpy() * spread).astype(np.float32)
    if direction.shape != (128,) or not np.isfinite(direction).all():
        raise ValueError("Invalid teacher readout")

    order = frame.with_row_index("row").sort(KEYS)["row"].to_numpy()
    frame = frame[order]
    hidden = np.asarray(saved[order], dtype=np.float32)
    hidden -= mean
    hidden /= spread
    np.clip(hidden, -8, 8, out=hidden)
    layout = FeedLoss(frame)
    timestamps = frame["timestamp"].to_numpy()[layout.starts]
    users = frame["user_id"].to_numpy()[layout.starts]
    old = timestamps <= FIT_END
    protected = np.unique(users[~old & (users > 0)])
    train = old & ~np.isin(users, protected)
    if (int(old.sum()), int(train.sum()), int((~old).sum())) != (7543, 7533, 6880):
        raise ValueError("Wrong protected fit/held feeds")
    fit_rows = np.repeat(train, layout.counts)
    held_rows = np.repeat(~old, layout.counts)
    repeated_size = np.repeat(layout.counts, layout.counts)
    feed, item = (frame[k].to_numpy() for k in KEYS)

    baseline, meta, official_ranks, r02, incumbent, reference_hashes = load_reference(VAL, R02, SID)
    if not baseline.select(*KEYS, "target").equals(
        frame.filter(held_rows).select(
            pl.col(KEYS).cast(pl.Int64), pl.col("target").cast(pl.Int8)
        )
    ):
        raise ValueError("Held keys or labels differ from official raw validation")
    first = np.repeat(old, layout.counts)
    fit_predictions = load_scores(frame.filter(first), True)
    rank_votes = np.column_stack([ordinal(feed[first], item[first], raw) for raw in fit_predictions.T])
    ranks = np.empty(len(frame), dtype=np.float32)
    ranks[first] = ordinal(feed[first], item[first], rank_votes.mean(1, dtype=np.float64))
    ranks[held_rows] = official_ranks
    p_rank = ordinal(feed, item, frame["raw"].to_numpy())
    quantile = ndtri((ranks - 0.5) / repeated_size).astype(np.float32)
    teacher_quantile = ndtri((p_rank - 0.5) / repeated_size).astype(np.float32)
    fit_target = layout.target[fit_rows]
    fit_size = layout.counts[train]
    fit_anchor, fit_teacher = quantile[fit_rows], teacher_quantile[fit_rows]
    inverse_temperature = minimize_scalar(
        lambda scale: (
            listnet(scale * fit_anchor, fit_target, fit_size).mean()
            + listnet(scale * fit_teacher, fit_target, fit_size).mean()
        ) * .5,
        method="bounded", bounds=(0.1, 10.0), options={"xatol": 1e-5},
    )
    if not inverse_temperature.success:
        raise ValueError("Could not calibrate the common fit-only inverse temperature")
    scale = float(inverse_temperature.x)
    anchor = quantile * scale
    np.testing.assert_array_equal(ordinal(feed, item, anchor), ranks)
    teacher = np.full(len(layout.counts), np.nan, dtype=np.float32)
    teacher[train] = listnet(fit_teacher * scale, fit_target, fit_size)
    reference = (meta, r02, incumbent, official_ranks)
    data = {
        "hidden": hidden, "anchor": anchor, "teacher_loss": teacher,
        "target": layout.target, "counts": layout.counts, "starts": layout.starts,
        "fit": np.flatnonzero(train), "held": held_rows, "frame": frame, "direction": direction,
    }
    receipt = {
        "fit_feeds": int(train.sum()), "fit_candidates": int(fit_rows.sum()),
        "held_candidates": int(held_rows.sum()), "protected_fit_feeds_removed": int((old & ~train).sum()),
        "common_fit_inverse_temperature": scale, "p_checkpoint_sha256": teacher_hash,
        "cache_rows_sha256": digest(cache / "validation.parquet"),
        "cache_hidden_sha256": digest(cache / "validation.npy"),
        "oof_score_sha256": {str(s): digest(OOF / f"oof_nn_seed-{s}.parquet") for s in R02_SEEDS},
        "held_reference_sha256": reference_hashes,
    }
    return data, reference, receipt


def permute_by_width(gate, sizes, rng):
    active = gate.numpy().copy()
    shuffled = active.copy()
    width_bands = np.searchsorted([51, 120], sizes.numpy(), side="right")
    for band in np.unique(width_bands):
        selected = width_bands == band
        shuffled[selected] = rng.permutation(shuffled[selected])
        if np.count_nonzero(active[selected]) != np.count_nonzero(shuffled[selected]):
            raise ValueError("Shuffle must preserve the number activated in every width band")
    return torch.from_numpy(shuffled)


def fit_students(data, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    permute = np.random.default_rng(seed + 721)
    model = Student(data["direction"])
    parent_logit, _ = model(torch.from_numpy(data["hidden"][:2048]),
                            torch.from_numpy(data["anchor"][:2048]))
    torch.testing.assert_close(parent_logit, torch.from_numpy(data["anchor"][:2048]), rtol=0, atol=0)
    students = {arm: copy.deepcopy(model) for arm in ARMS}
    optimizers = {arm: torch.optim.AdamW(network.parameters(), lr=.001, weight_decay=.01)
                  for arm, network in students.items()}
    notes = []
    schedules = hashlib.sha256()
    for epoch in range(EPOCHS):
        sums = {arm: {"listnet": 0., "alignment": 0., "latent_step": 0.} for arm in ARMS}
        visits, active, changed, updates = 0, 0, 0, 0
        order = rng.permutation(data["fit"])
        order = order[np.argsort(data["counts"][order] // 32, kind="stable")]
        batches = np.split(order, np.arange(BATCH, len(order), BATCH))
        for index in rng.permutation(len(batches)):
            chosen = batches[index]
            schedules.update(chosen.astype("<i8").tobytes())
            rows, group, sizes = grouped_rows(data["counts"], data["starts"], chosen)
            x, base, target = (torch.from_numpy(data[key][rows]) for key in ("hidden", "anchor", "target"))
            p_loss = torch.from_numpy(data["teacher_loss"][chosen])
            for arm in ARMS:
                score, delta = students[arm](x, base)
                probability = logprob(score[:, None], group, len(chosen))
                losses = sum_in_feeds(-target[:, None] * probability, group, len(chosen)).flatten()
                movement = sum_in_feeds(delta.abs().mean(1, keepdim=True), group, len(chosen)).flatten() / sizes
                if arm == "conditional":
                    gate = p_loss < losses.detach()
                    shuffled = permute_by_width(gate, sizes, permute)
                    active += int(gate.sum())
                    changed += int((gate != shuffled).sum())
                use = gate if arm == "conditional" else shuffled
                penalty = ((movement * use).sum() / use.sum().clamp(min=1)
                           if arm != "labels" else torch.zeros(()))
                objective = losses.mean() + penalty
                if not torch.isfinite(objective):
                    raise FloatingPointError("Nonfinite training loss")
                optimizers[arm].zero_grad(set_to_none=True)
                objective.backward()
                optimizers[arm].step()
                sums[arm]["listnet"] += float(losses.detach().sum())
                sums[arm]["alignment"] += float(penalty.detach())
                sums[arm]["latent_step"] += float(movement.detach().sum())
            visits += len(chosen)
            updates += 1
        row = {"epoch": epoch + 1, "updates_each": updates, "visits_each": visits,
               "gate_active_each": active, "gate_disagreements": changed,
               "arms": {arm: {"mean_listnet": values["listnet"] / visits,
                              "mean_alignment_per_step": values["alignment"] / updates,
                              "mean_latent_l1": values["latent_step"] / visits}
                        for arm, values in sums.items()}}
        notes.append(row)
        print(json.dumps({"seed": seed, **row}), flush=True)
    return students, {"epochs": notes, "visit_order_sha256": schedules.hexdigest()}


@torch.inference_mode()
def infer(students, data):
    scores = {}
    rows = np.flatnonzero(data["held"])
    for name, model in students.items():
        model.eval()
        output = []
        for start in range(0, len(rows), 16384):
            chosen = rows[start:start + 16384]
            x, base = (torch.from_numpy(data[key][chosen]) for key in ("hidden", "anchor"))
            output.append(model(x, base)[0].numpy())
        scores[name] = np.concatenate(output)
    return scores


def evaluate(raw, data, reference):
    meta, r02, incumbent, r02_ranks = reference
    feed, item, labels = (data["frame"][k].to_numpy()[data["held"]] for k in (*KEYS, "target"))
    rank_scores = {"r02": r02, "sid": incumbent}
    active = meta["sid_active"].to_numpy()
    for arm in ARMS:
        seed_ranks = [ordinal(feed, item, raw[seed][arm]) for seed in SEEDS]
        rank = ordinal(feed, item, np.column_stack(seed_ranks).mean(1, dtype=np.float64))
        blend = ordinal(feed, item, 3 * r02_ranks + rank)
        rank_scores[arm] = per_feed_ndcg(feed, labels, rank)[1]
        rank_scores[f"sid_{arm}"] = np.where(active, incumbent, per_feed_ndcg(feed, labels, blend)[1])
        for seed, orders in zip(SEEDS, seed_ranks):
            rank_scores[f"{arm}-{seed}"] = per_feed_ndcg(feed, labels, orders)[1]
    pairs = [
        ("conditional", "shuffled"), ("conditional", "labels"), ("conditional", "r02"),
        ("sid_conditional", "sid_shuffled"), ("sid_conditional", "sid_labels"),
        ("sid_conditional", "sid"), ("sid_shuffled", "sid"), ("sid_labels", "sid"),
        *((f"conditional-{seed}", f"shuffled-{seed}") for seed in SEEDS),
    ]
    early = meta["tuning"].to_numpy()
    users = meta["user_cluster"].to_numpy()
    return {phase: {
        "feeds": int(selected.sum()),
        "ndcg": {name: float(v[selected].mean()) for name, v in rank_scores.items()},
        "paired": {f"{a}_vs_{b}": paired_bootstrap(
            (rank_scores[a] - rank_scores[b])[selected], users[selected]
        ) for a, b in pairs},
    } for phase, selected in (("early", early), ("late", ~early))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    data, reference, inputs = load_data(args.cache)
    reports, predictions = {}, {}
    print(json.dumps({"fit": inputs["fit_feeds"], "held": inputs["held_candidates"],
                      "temperature": inputs["common_fit_inverse_temperature"]}), flush=True)
    for seed in SEEDS:
        students, reports[seed] = fit_students(data, seed)
        predictions[seed] = infer(students, data)
    value = {"protocol_sha256": digest(Path(__file__).with_name("protocol.json")),
             "code_sha256": digest(Path(__file__)), "inputs": inputs,
             "training": reports, "validation": evaluate(predictions, data, reference)}
    args.output.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

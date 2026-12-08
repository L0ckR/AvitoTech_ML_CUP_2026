"""Measure whether a controlled r02 KL keeps useful order through randomized fitting."""

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.special import ndtri

from experiments.neural_fulltrain_20261117.compare import KEYS, digest, ordinal, paired_bootstrap, per_feed_ndcg
from experiments.target_039.domain_heads.measure import ResidualHeads
from experiments.target_039.learning_scale.measure import CACHE, FIT_END, SEEDS, read, reference
from experiments.target_039.response_count.measure import BATCH, STEPS, VISITS, grouped_rows, logprob
from experiments.target_039.retrieval.measure import R02, load_scores

ROOT = Path(__file__).resolve().parents[3]
SID = ROOT / "experiments/sid_next_item/segments/history-val.parquet"
ARMS = ("labels", "uniform", "agreement", "shuffled")


def anchors(cache, lengths, starts):
    frame = pl.read_parquet(cache / "validation.parquet", columns=[*KEYS, "target", "timestamp"])
    grouped = frame["feed_id"].to_numpy()[starts]
    if len(grouped) != len(np.unique(grouped)):
        raise ValueError("Expected contiguous official feed rows")
    scores = np.empty(len(frame), dtype=np.float32)
    ranks = np.empty(len(frame), dtype=np.int32)
    agreement = np.empty(len(frame), dtype=bool)
    length = np.repeat(lengths, lengths)
    first = frame["timestamp"].to_numpy() <= FIT_END
    for is_fit in (True, False):
        ids = np.flatnonzero(first == is_fit)
        order = frame[ids].select(KEYS).with_row_index("row").sort(KEYS)["row"].to_numpy()
        sorted_ids = ids[order]
        subset = frame[sorted_ids].select(*KEYS, "target")
        raw = load_scores(subset, is_fit)
        feed, item = (subset[key].to_numpy() for key in KEYS)
        by_seed = np.column_stack([ordinal(feed, item, col) for col in raw.T])
        maximum_votes = (by_seed == length[sorted_ids, None]).sum(axis=1)
        rank = ordinal(feed, item, by_seed.sum(1))
        counts = length[sorted_ids]
        starts_here = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1]
        unanimous = np.maximum.reduceat(maximum_votes, starts_here) == 3
        scores[sorted_ids] = ndtri((rank - 0.5) / counts)
        ranks[sorted_ids] = rank
        agreement[sorted_ids] = np.repeat(unanimous, counts[starts_here])
    return frame, scores, ranks, agreement[starts]


def fixed_coefficients(lengths, dates, agreement, fit, seed):
    uniform = np.full(len(fit), 0.5, dtype=np.float32)
    adaptive = np.where(agreement[fit], 1.5, 0.5).astype(np.float32)
    adaptive *= 0.5 / adaptive.mean()
    shuffled = adaptive.copy()
    bucket = np.searchsorted([51, 120], lengths[fit], side="right")
    regime = (dates[fit] // 86_400) * 3 + bucket
    rng = np.random.default_rng(seed + 913)
    for code in np.unique(regime):
        mask = regime == code
        shuffled[mask] = rng.permutation(adaptive[mask])
    variants = (np.zeros_like(uniform), uniform, adaptive, shuffled)
    return {arm: np.bincount(fit, weights=values, minlength=len(lengths)).astype(np.float32)
            for arm, values in zip(ARMS, variants)}


def training_step(model, optimizer, pack, anchor, coefficient, indices):
    rows, group, _ = grouped_rows(pack["counts"], pack["starts"], indices)
    data = torch.from_numpy(pack["hidden"][rows])
    previous = torch.from_numpy(anchor[rows, None])
    current = previous + model(data, None, domain_specific=False)[:, None]
    scores = logprob(current, group, len(indices)).squeeze(1)
    prior = logprob(previous, group, len(indices)).squeeze(1)
    target = torch.from_numpy(pack["target"][rows])
    weight = torch.from_numpy(coefficient[indices])[group]
    rank_loss = -torch.dot(target, scores) / len(indices)
    retain = torch.dot(weight * prior.exp(), prior - scores) / len(indices)
    optimizer.zero_grad(set_to_none=True)
    loss = rank_loss + retain
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite ranking adaptation loss")
    loss.backward()
    optimizer.step()
    return float(rank_loss.detach()), float(retain.detach())


@torch.inference_mode()
def scores(model, x, anchors):
    model.eval()
    result = []
    for start in range(0, len(x), 16384):
        end = min(start + 16384, len(x))
        delta = model(torch.from_numpy(x[start:end]), None, domain_specific=False).numpy()
        result.append(anchors[start:end] + delta)
    return np.concatenate(result)


def run(cache, threads):
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    original_pack, held, evaluation_x, dates, cutoff = read(cache)
    frame, start, reference_ranks, agreement = anchors(cache, original_pack["counts"], original_pack["starts"])
    _, r02_ndcg, scored_times, users, scored_ids = reference(held, R02)
    suffix = scored_times > cutoff
    frame_suffix = frame["timestamp"].to_numpy() > cutoff
    hidden_suffix = held["timestamp"].to_numpy() > cutoff
    keys = frame.filter(frame_suffix).select(*KEYS, "target")
    order = keys.with_row_index("row").sort(KEYS)["row"].to_numpy()
    selected = start[frame_suffix]
    if not keys.equals(held.filter(hidden_suffix).select(*KEYS, "target")):
        raise ValueError("Archived score rows and hidden features are misaligned")
    hidden = evaluation_x[hidden_suffix]
    fe, it, y = (keys[key].to_numpy()[order] for key in (*KEYS, "target"))
    ids, sizes = np.unique(fe, return_counts=True)
    np.testing.assert_array_equal(ids, scored_ids[suffix])

    def measure(rank):
        evaluated, result = per_feed_ndcg(fe, y, rank)
        np.testing.assert_array_equal(evaluated, ids)
        return result

    base = reference_ranks[frame_suffix][order]
    np.testing.assert_allclose(measure(base), r02_ndcg[suffix], rtol=0, atol=1e-12)
    sid = (pl.read_parquet(SID).filter(pl.col("feed_id").is_in(pl.Series(ids).implode()))
           .sort("feed_id"))
    np.testing.assert_array_equal(sid["feed_id"].to_numpy(), ids)
    np.testing.assert_allclose(sid["r02"], r02_ndcg[suffix], rtol=0, atol=1e-12)
    incumbent = np.where((sizes >= 51) & (sizes <= 119), sid["deployment_behavioral"], r02_ndcg[suffix])
    fit = np.flatnonzero(dates <= cutoff)
    if (len(fit), len(ids)) != (12027, 2396):
        raise ValueError("Expected the fixed expansion and suffix")
    predictions, training = {name: [] for name in ARMS}, {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        visits = np.concatenate([rng.permutation(fit) for _ in range(math.ceil(VISITS / len(fit)))])[:VISITS]
        coefficients = fixed_coefficients(original_pack["counts"], dates, agreement, fit, seed)
        initial = ResidualHeads()
        np.testing.assert_array_equal(ordinal(fe, it, scores(initial, hidden, selected)[order]), base)
        for name in ARMS:
            model = copy.deepcopy(initial)
            opt = torch.optim.SGD(model.parameters(), lr=0.03, momentum=0.9, weight_decay=0.0001)
            losses = [training_step(model, opt, original_pack, start, coefficients[name], batch)
                      for batch in visits.reshape(-1, BATCH)]
            if len(losses) != STEPS or abs(losses[0][1]) > 1e-7:
                raise ValueError("Unexpected update budget or initial retention penalty")
            predictions[name].append(ordinal(fe, it, scores(model, hidden, selected)[order]))
            stats = {"rank_loss": float(np.mean(losses, axis=0)[0]),
                     "retention_loss": float(np.mean(losses, axis=0)[1]),
                     "coefficient_mean": float(coefficients[name][fit].mean())}
            training[f"{seed}/{name}"] = stats
            print(json.dumps({"seed": seed, "arm": name, **stats}), flush=True)
    learned = {name: ordinal(fe, it, vals[0] + vals[1]) for name, vals in predictions.items()}
    ndcg = {name: measure(rank) for name, rank in learned.items()}
    ndcg.update(r02=r02_ndcg[suffix], sid=incumbent)
    row_lengths = np.repeat(sizes, sizes)
    first = np.flatnonzero(base == row_lengths)
    effects = {}
    for name, rank in learned.items():
        top = np.flatnonzero(rank == row_lengths)
        changed = top != first
        effects[name] = {"changed_from_r02": int(changed.sum()),
                         "r02_top1_positive_rate": float(y[first].mean()),
                         "model_top1_positive_rate": float(y[top].mean()),
                         "improved_top1_labels": int((y[top] > y[first]).sum()),
                         "degraded_top1_labels": int((y[top] < y[first]).sum())}
    pairs = (("uniform", "labels"), ("agreement", "uniform"), ("agreement", "shuffled"))
    pairs += tuple((name, base_name) for name in ARMS for base_name in ("r02", "sid"))
    return {"fit_feeds": len(fit), "heldout_feeds": len(ids), "teacher_unanimity_fit": float(agreement[fit].mean()),
            "updates_each": STEPS, "visits_each": VISITS, "training": training, "sid_validation_sha256": digest(SID),
            "top1": effects,
            "ndcg": {k: float(v.mean()) for k, v in ndcg.items()},
            "comparisons": {f"{a}_vs_{b}": paired_bootstrap(ndcg[a] - ndcg[b], users[suffix]) for a, b in pairs}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    result = run(args.cache, args.threads)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

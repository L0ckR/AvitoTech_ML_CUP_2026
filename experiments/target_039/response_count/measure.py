"""Compare weighted ListNet to response-count experts at matched update budgets."""

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import polars as pl
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F

from experiments.target_039.learning_scale.measure import CACHE, FIT_END, R02, SEEDS, read, reference
from experiments.neural_fulltrain_20261117.compare import KEYS, ordinal, paired_bootstrap, per_feed_ndcg

BATCH, STEPS = 64, 308
VISITS = BATCH * STEPS
RATE = 0.03


def sum_in_feeds(values, group, count):
    rows = group[:, None].expand_as(values)
    return values.new_zeros((count, values.shape[1])).scatter_add_(0, rows, values)


def logprob(logits, group, count):
    rows = group[:, None].expand_as(logits)
    maximum = logits.new_full((count, logits.shape[1]), -torch.inf).scatter_reduce_(
        0, rows, logits.detach(), reduce="amax",
    )
    centered = logits - maximum[group]
    return centered - sum_in_feeds(centered.exp(), group, count)[group].log()


class ResponseHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.LayerNorm(128), nn.Linear(128, 64), nn.GELU())
        self.candidate = nn.Linear(64, 2, bias=False)
        self.mode = nn.Linear(66, 1)
        nn.init.zeros_(self.candidate.weight)

    def forward(self, hidden, raw, group, length):
        state = self.body(hidden)
        count = len(length)
        pooled = sum_in_feeds(state, group, count) / length[:, None]
        moments = sum_in_feeds(torch.stack((raw, raw.square()), dim=1), group, count) / length[:, None]
        spread = (moments[:, 1] - moments[:, 0].square()).clamp(min=0, max=25)
        context = torch.cat((pooled, length[:, None].float().log() - 4, spread[:, None]), dim=1)
        return self.candidate(state), self.mode(context).squeeze(1)


def grouped_rows(counts, starts, chosen):
    sizes = counts[chosen]
    owner = np.repeat(np.arange(len(sizes)), sizes)
    offsets = np.repeat(np.r_[0, sizes.cumsum()[:-1]], sizes)
    rows = np.arange(len(owner)) + starts[chosen][owner] - offsets
    return rows, torch.from_numpy(owner), torch.from_numpy(sizes)


def mass_by_feed(target, starts):
    positives = np.add.reduceat(target > 0, starts)
    if positives.min() < 1:
        raise ValueError("Expected all curated randomized feeds to have positives")
    discounts = 1 / np.log2(np.arange(2, positives.max() + 2))
    return positives > 1, (positives / discounts.cumsum()[positives - 1]).astype(np.float32)


def update(model, optimizer, data, mode, mass, chosen, specialize):
    rows, group, sizes = grouped_rows(data["counts"], data["starts"], chosen)
    hidden, raw, target = (torch.from_numpy(data[key][rows]) for key in ("hidden", "fixed", "target"))
    multi = torch.from_numpy(mode[chosen])
    weight = torch.from_numpy(mass[chosen])
    correction, gate = model(hidden, raw, group, sizes)
    if specialize:
        use = correction.gather(1, multi[group, None].long())
    else:
        use = correction.sum(1, keepdim=True) / math.sqrt(2)
    logp = logprob(raw[:, None] + use, group, len(chosen)).squeeze(1)
    rank_loss = -torch.dot(target * weight[group], logp) / weight.sum()
    gate_loss = torch.dot(weight, F.binary_cross_entropy_with_logits(gate, multi.float(), reduction="none")) / weight.sum()
    loss = rank_loss + 0.2 * gate_loss
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite count-specialized ranker")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return float(loss.detach())


def train(model, pack, mode, mass, order, specialize):
    optimizer = torch.optim.SGD(model.parameters(), lr=RATE, momentum=0.9, weight_decay=0.0001)
    model.train()
    losses = []
    for epoch in np.array_split(order, 2):
        values = [update(model, optimizer, pack, mode, mass, chosen, specialize)
                  for chosen in epoch.reshape(-1, BATCH)]
        losses.append(float(np.mean(values)))
    return losses


@torch.inference_mode()
def infer(model, frame, x, specialize):
    feed = frame["feed_id"].to_numpy()
    starts = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1]
    sizes = np.diff(np.r_[starts, len(feed)])
    keys = feed[starts]
    order = np.argsort(keys)
    if len(np.unique(keys)) != len(keys):
        raise ValueError("Expected complete contiguous feeds for prediction")
    raw = frame["raw"].to_numpy()
    mode, _ = mass_by_feed(frame["target"].to_numpy(), starts)
    combined = np.empty(len(x), dtype=np.float32)
    oracle = np.empty_like(combined) if specialize else None
    gate_values = np.empty(len(keys), dtype=np.float32)
    model.eval()
    for chosen in np.array_split(np.arange(len(keys)), math.ceil(len(keys) / BATCH)):
        rows, group, length = grouped_rows(sizes, starts, chosen)
        fixed = torch.from_numpy(raw[rows])
        correction, gate = model(torch.from_numpy(x[rows]), fixed, group, length)
        gate_values[chosen] = gate.sigmoid().numpy()
        if specialize:
            logp = logprob(fixed[:, None] + correction, group, len(chosen))
            mass = torch.stack((F.logsigmoid(-gate), F.logsigmoid(gate)), dim=1)
            combined[rows] = torch.logsumexp(logp + mass[group], dim=1).numpy()
            true_mode = torch.from_numpy(mode[chosen])[group, None].long()
            oracle[rows] = logp.gather(1, true_mode).squeeze(1).numpy()
        else:
            combined[rows] = (fixed + correction.sum(1) / math.sqrt(2)).numpy()
    return combined, oracle, gate_values[order], mode[order], sizes[order]


def experiment(cache, r02, threads):
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    pack, frame, x, dates, cutoff = read(cache)
    _, original, _, users, feed_ids = reference(frame, r02)
    mask = frame["timestamp"].to_numpy() > cutoff
    suffix, x = frame.filter(mask), x[mask]
    ids = suffix["feed_id"].unique().sort().to_numpy()
    valid = np.isin(feed_ids, ids)
    original, users = original[valid], users[valid]
    order = suffix.select(KEYS).with_row_index("row").sort(KEYS)["row"].to_numpy()
    feed, item, y = (suffix[name].to_numpy()[order] for name in (*KEYS, "target"))

    def score_values(ranks):
        ids_scored, value = per_feed_ndcg(feed, y, ranks)
        np.testing.assert_array_equal(ids_scored, ids)
        return value

    if len(ids) != 2396 or cutoff != 1790254208:
        raise ValueError("Evaluation must use the frozen suffix")
    fit = {name: dates <= end for name, end in (("old", FIT_END), ("expanded", cutoff))}
    pool = np.flatnonzero(fit["expanded"])
    mode, mass = mass_by_feed(pack["target"], pack["starts"])
    ranks, diagnostics, training = {}, {}, {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        initial = ResponseHeads()
        rng = np.random.default_rng(seed)
        shuffled = np.concatenate([rng.permutation(pool) for _ in range(math.ceil(VISITS / fit["old"].sum()))])
        for scope, eligible in fit.items():
            chosen = shuffled[eligible[shuffled]][:VISITS]
            if len(chosen) != VISITS or not np.array_equal(np.unique(chosen), np.flatnonzero(eligible)):
                raise ValueError("Randomized training budget or cutoff changed")
            for arm in ("pooled", "count"):
                name = f"{scope}_{arm}"
                model = copy.deepcopy(initial)
                trained = train(model, pack, mode, mass, chosen, arm == "count")
                values, oracle, probability, target, sizes = infer(model, suffix, x, arm == "count")
                ranks.setdefault(name, []).append(ordinal(feed, item, values[order]))
                if oracle is not None:
                    ranks.setdefault(f"{name}_known_type", []).append(ordinal(feed, item, oracle[order]))
                key = f"{seed}/{name}"
                training[key] = {"mean_loss": trained, "candidate_visits": int(pack["counts"][chosen].sum())}
                diagnostics[key] = {"count_auc": float(roc_auc_score(target, probability))}
                print(json.dumps({"run": key, **training[key], **diagnostics[key]}), flush=True)
    values = {k: score_values(ordinal(feed, item, v[0] + v[1])) for k, v in ranks.items()}
    values["r02"] = original
    compares = (("expanded_count", "expanded_pooled"), ("old_count", "old_pooled"),
                ("expanded_pooled", "old_pooled"), ("expanded_count", "old_count"),
                ("expanded_count", "r02"), ("expanded_pooled", "r02"),
                ("expanded_count_known_type", "expanded_count"))
    return {
        "evaluation_feeds": len(ids), "known_mode_share_multiple": float(target.mean()),
        "plan": {"seeds": SEEDS, "steps_each": STEPS, "batch_feeds": BATCH, "cutoff": cutoff, "visits_each": VISITS},
        "diagnostics": diagnostics, "training": training,
        "ndcg": {k: float(v.mean()) for k, v in values.items()},
        "comparisons": {f"{a}_vs_{b}": paired_bootstrap(values[a] - values[b], users) for a, b in compares},
        "lengths": {label: {"feeds": int(take.sum()), **paired_bootstrap((values["expanded_count"] - values["expanded_pooled"])[take], users[take])}
                    for label, take in (("up_to_50", sizes <= 50), ("51_119", (sizes > 50) & (sizes < 120)), ("120_plus", sizes >= 120))},
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--cache", type=Path, default=CACHE)
    cli.add_argument("--r02", type=Path, default=R02)
    cli.add_argument("--threads", type=int, default=4)
    args = cli.parse_args()
    result = experiment(args.cache, args.r02, args.threads)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

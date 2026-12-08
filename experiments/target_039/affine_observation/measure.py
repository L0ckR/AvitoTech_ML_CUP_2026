"""Compare bounded P observation noise with an equally sized logistic P link."""

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.special import expit, logit
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.target_039.domain_heads.measure import (
    CACHE,
    FIT_END,
    KEYS,
    R02,
    TUNE_END,
    FeedLoss,
    checked_scores,
    load_part,
    normalize,
    ordinal,
    paired_bootstrap,
    per_feed_ndcg,
)

SID = ROOT / "solution/sid-next-item-20261118/per_feed.parquet"
SEED = 666
R_BATCH = 64
P_BATCH = 32
N_GROUPS = 17
EPOCHS = 2
P_WEIGHT = 0.5


def position_group(frame):
    pos = frame["pos"].to_numpy()
    max_pos = frame["max_pos"].to_numpy()
    if ((pos < 0) | (pos > max_pos)).any():
        raise ValueError("Production position is inconsistent with the cached feed")
    distance = max_pos - pos
    group = np.searchsorted([1, 2, 5, 10, 20, 40, 80, 160], pos, side="right")
    tail = distance < 4
    group[tail] = 9 + distance[tail] + 4 * (max_pos[tail] >= 30)
    return group.astype(np.int64)


def fields(frame, x, reference_scale, source=False):
    slate = FeedLoss(frame)
    base = slate.center(frame["raw"].to_numpy()) / reference_scale
    user = frame["user_id"].to_numpy()[slate.starts]
    feed = frame["feed_id"].to_numpy()[slate.starts].astype(np.int64)
    return {
        "x": x,
        "raw": np.clip(base, -8, 8).astype(np.float32),
        "log_count": np.log(slate.counts[slate.groups]).astype(np.float32),
        "y": frame["target"].to_numpy().astype(np.float32),
        "starts": slate.starts,
        "count": slate.counts,
        "cluster": np.where(user > 0, user, -1 - feed),
        "g": position_group(frame) if source else np.zeros(len(frame), dtype=np.int64),
    }


def data():
    parts = [load_part(CACHE, f"production-{i}") for i in range(4)]
    p = pl.concat([frame for frame, _ in parts[:3]])
    ph, xh = parts[3]
    x = np.concatenate([values for _, values in parts[:3]])
    r, xr = load_part(CACHE, "validation")
    mask = r["timestamp"].to_numpy() <= FIT_END
    rr, rh = r.filter(mask), r.filter(~mask)
    counts = [frame["feed_id"].n_unique() for frame in (p, ph, rr, rh)]
    if counts != [2304, 768, 7543, 6880]:
        raise ValueError("Wrong cached feed split")
    if p["holdout"].any() or not ph["holdout"].all():
        raise ValueError("Wrong production holdout assignment")
    if set(p["feed_id"].unique()) & set(ph["feed_id"].unique()):
        raise ValueError("Production fit and held feeds must be disjoint")
    if max(p["timestamp"].max(), ph["timestamp"].max()) >= rr["timestamp"].min():
        raise ValueError("Production does not precede randomized fit")
    if rr["timestamp"].max() >= rh["timestamp"].min():
        raise ValueError("Randomized train and held timestamps overlap")
    scale = float(FeedLoss(rr).center(rr["raw"].to_numpy()).std())
    mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = x.std(axis=0, dtype=np.float64).astype(np.float32).clip(min=1e-5)
    packs = (
        fields(p, normalize(x, mean, std), scale, True),
        fields(ph, normalize(np.asarray(xh).copy(), mean, std), scale, True),
        fields(rr, normalize(xr[mask], mean, std), scale),
        fields(rh, normalize(xr[~mask], mean, std), scale),
    )
    return packs, rh, scale


class Relevance(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(128, 64), nn.LayerNorm(64), nn.GELU(),
            nn.Linear(64, 1, bias=False),
        )
        nn.init.zeros_(self.body[-1].weight)
        self.intercept = nn.Parameter(torch.tensor(0.4))
        self.temperature = nn.Parameter(torch.tensor(0.0))

    def forward(self, x, raw, log_count):
        return (
            self.intercept + self.temperature.exp() * raw
            - log_count + self.body(x).squeeze(-1)
        )


class Observation(nn.Module):
    def __init__(self, g, z, y, affine):
        super().__init__()
        self.affine = affine
        intercept, slope = np.zeros(N_GROUPS), np.zeros(N_GROUPS)
        for group in range(N_GROUPS):
            take = g == group
            if not take.any():
                continue
            rate = np.clip(y[take].mean(), 1e-4, 1 - 1e-4)
            scores = z[take]
            if affine:
                r = expit(scores).mean()
                gap = min(
                    0.65,
                    0.8 * rate / max(r, 1e-6),
                    0.8 * (1 - rate) / max(1 - r, 1e-6),
                )
                low = rate - gap * r
                intercept[group] = logit(low)
                slope[group] = logit(gap / (1 - low))
            else:
                lower, upper = -30.0, 30.0
                for _ in range(40):
                    middle = (lower + upper) / 2
                    if expit(scores + middle).mean() < rate:
                        lower = middle
                    else:
                        upper = middle
                intercept[group] = (lower + upper) / 2
        self.intercept = nn.Parameter(torch.from_numpy(intercept.astype(np.float32)))
        self.slope = nn.Parameter(torch.from_numpy(slope.astype(np.float32)))

    def forward(self, score, g):
        intercept, coefficient = self.intercept[g], self.slope[g]
        if self.affine:
            floor = intercept.sigmoid()
            width = (1 - floor) * coefficient.sigmoid()
            return floor + width * score.sigmoid()
        return (intercept + coefficient.clamp(-3, 3).exp() * score).sigmoid()


def conditioned_terms(p, target, group, count):
    """Return the slate NLL and marginals, both conditional on some positive."""
    p = p.clamp(1e-7, 1 - 1e-7)
    log_not = (-p).log1p()
    bce = -(target * p.log() + (1 - target) * log_not)
    log_no_action = p.new_zeros(count).scatter_add_(0, group, log_not)
    hit = -torch.expm1(log_no_action)
    joint = p.new_zeros(count).scatter_add_(0, group, bce)
    return joint + hit.log(), (p / hit[group]).clamp(1e-7, 1 - 1e-7)


def sample(pack, selected):
    sizes = pack["count"][selected]
    group = np.repeat(np.arange(len(selected)), sizes)
    within = np.arange(sizes.sum()) - np.repeat(np.r_[0, sizes.cumsum()[:-1]], sizes)
    rows = pack["starts"][selected][group] + within
    data = tuple(
        torch.from_numpy(pack[name][rows]) for name in ("x", "raw", "log_count", "g", "y")
    )
    return data + (torch.from_numpy(group), len(selected))


def loss_for(net, channel, draw):
    x, raw, n, g, y, group, count = draw
    latent = net(x, raw, n)
    p = latent.sigmoid() if channel is None else channel(latent, g)
    nll, _ = conditioned_terms(p, y, group, count)
    return nll.mean()


def train(net, channel, r, p, schedule):
    parameters = list(net.parameters()) + ([] if channel is None else list(channel.parameters()))
    opt = torch.optim.AdamW(parameters, lr=0.003, weight_decay=0.001)
    losses = []
    for r_order, p_order in schedule:
        totals = []
        for step, start in enumerate(range(0, len(r_order), R_BATCH)):
            r_loss = loss_for(net, None, sample(r, r_order[start : start + R_BATCH]))
            loss = r_loss
            if channel is not None:
                p_draw = sample(p, p_order[step * P_BATCH : (step + 1) * P_BATCH])
                loss = loss + P_WEIGHT * loss_for(net, channel, p_draw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 2.0)
            opt.step()
            totals.append(float(loss.detach()))
        losses.append(float(np.mean(totals)))
    return losses


@torch.inference_mode()
def latent(model, pack):
    outputs = []
    for s in range(0, len(pack["x"]), 16384):
        values = tuple(torch.from_numpy(pack[k][s : s + 16384]) for k in (
            "x", "raw", "log_count"
        ))
        outputs.append(model(*values).numpy())
    return np.concatenate(outputs)


@torch.inference_mode()
def observed(model, channel, pack):
    z = torch.from_numpy(latent(model, pack))
    p = z.sigmoid() if channel is None else channel(z, torch.from_numpy(pack["g"]))
    groups = torch.from_numpy(np.repeat(np.arange(len(pack["count"])), pack["count"]))
    target = torch.from_numpy(pack["y"])
    nll, marg = conditioned_terms(p, target, groups, len(pack["count"]))
    bce = -(target * marg.log() + (1 - target) * (-marg).log1p()).numpy()
    cat = pack["g"]
    terminal = (cat == 11) | (cat == 13)
    report = {
        "conditional_nll_per_feed": float(nll.mean()),
        "conditional_marginal_bce_per_candidate": float(bce.mean()),
        "terminal_candidate_bce": float(bce[terminal].mean()) if terminal.any() else None,
        "other_candidate_bce": float(bce[~terminal].mean()),
    }
    return report, nll.numpy()


def evaluate(meta, score_by_arm):
    order = meta.select(KEYS).with_row_index("row").sort(KEYS)["row"].to_numpy()
    rows = meta[order].with_columns(
        pl.col(KEYS).cast(pl.Int64),
        (pl.col("timestamp") <= TUNE_END).alias("tuning"),
    )
    f, i, y = [rows[name].to_numpy() for name in (*KEYS, "target")]
    f_unique, starts, counts = np.unique(f, return_index=True, return_counts=True)
    user = rows["user_id"].to_numpy()[starts]
    cluster = np.where(user > 0, user, -1 - f_unique.astype(np.int64))
    early = rows["tuning"].to_numpy()[starts]
    if (int(early.sum()), int((~early).sum())) != (2069, 4811):
        raise ValueError("Unexpected evaluation waves")
    ref = checked_scores(
        R02 / "ensemble-validation.parquet", rows, labels=True
    )["score"].to_numpy()
    rd = per_feed_ndcg(f, y, ref)[1]
    sid = pl.read_parquet(SID).sort("feed_id")
    np.testing.assert_array_equal(sid["feed_id"].to_numpy(), f_unique)
    np.testing.assert_allclose(sid["r02"].to_numpy(), rd, atol=1e-12, rtol=0)
    gate = (counts >= 51) & (counts <= 119)
    incumbent = np.where(gate, sid["deployment_behavioral"].to_numpy(), rd)
    value = {"r02": rd, "sid": incumbent}
    for name, score in score_by_arm.items():
        rank = ordinal(f, i, score[order])
        value[name] = per_feed_ndcg(f, y, rank)[1]
        mixed = per_feed_ndcg(f, y, ordinal(f, i, 3 * ref + rank))[1]
        value[f"preserve_sid_{name}"] = np.where(gate, incumbent, mixed)
    compare = (
        ("affine", "logistic"),
        ("affine", "r_only"),
        ("affine", "r02"),
        ("preserve_sid_affine", "preserve_sid_logistic"),
        ("preserve_sid_affine", "sid"),
    )
    return {
        wave: {
            "feeds": int(mask.sum()),
            "ndcg": {name: float(score[mask].mean()) for name, score in value.items()},
            "delta": {
                f"{a}_minus_{b}": paired_bootstrap((value[a] - value[b])[mask], cluster[mask])
                for a, b in compare
            },
        }
        for wave, mask in (("early", early), ("late", ~early))
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Destination for the results JSON")
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    (p, ph, r, rh), held_meta, scale = data()
    rng = np.random.default_rng(SEED)
    warm = Relevance()
    warm_order = rng.permutation(len(r["count"]))
    initial_loss = train(warm, None, r, p, [(warm_order, None)])
    z = latent(warm, p)
    r_draws = int(np.ceil(len(r["count"]) / R_BATCH))
    need_p = r_draws * P_BATCH
    schedule = []
    for _ in range(EPOCHS):
        r_order = rng.permutation(len(r["count"]))
        repeat = int(np.ceil(need_p / len(p["count"])))
        p_order = np.concatenate(
            [rng.permutation(len(p["count"])) for _ in range(repeat)]
        )[:need_p]
        schedule.append((r_order, p_order))
    a = {}
    reference = {}
    observed_by_feed = {}
    for name in ("r_only", "logistic", "affine"):
        net = copy.deepcopy(warm)
        link = None if name == "r_only" else Observation(p["g"], z, p["y"], name == "affine")
        p_before = None if link is None else observed(net, link, ph)[0]
        notes = train(net, link, r, p, schedule)
        reference[name] = latent(net, rh)
        p_after = None
        if link is not None:
            p_after, observed_by_feed[name] = observed(net, link, ph)
        held_r = observed(net, None, rh)[0]
        a[name] = {
            "training_loss": notes,
            "production_held_before_joint": p_before,
            "production_held_after_joint": p_after,
            "randomized_held_conditioned_loss": held_r["conditional_nll_per_feed"],
        }
        print(name, a[name], flush=True)
    p_comparison = paired_bootstrap(
        observed_by_feed["affine"].astype(np.float64) - observed_by_feed["logistic"],
        ph["cluster"],
    )
    p_comparison["delta_conditioned_nll"] = p_comparison.pop("delta_ndcg")
    p_comparison["larger_loss_feeds"] = p_comparison.pop("improved_feeds")
    p_comparison["smaller_loss_feeds"] = p_comparison.pop("degraded_feeds")
    result = {
        "config": {
            "source_fit_feeds": 2304, "source_held_feeds": 768, "target_fit_feeds": 7543,
            "warm_randomized_losses": initial_loss, "epochs": EPOCHS, "production_weight": P_WEIGHT,
            "raw_logit_scale": scale, "position_groups": N_GROUPS, "updates_per_epoch": r_draws,
            "seed": SEED, "threads": 3,
        },
        "arms": a,
        "production_affine_minus_logistic": p_comparison,
        "held_ranking": evaluate(held_meta, reference),
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

"""Test a strictly fit-only policy for the five highest r02 candidates."""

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

from experiments.neural_fulltrain_20261117.compare import KEYS, SEEDS, digest, ordinal, per_feed_ndcg
from experiments.neural_hypotheses_20261117.joint_analysis import paired_statistics

HERE = Path(__file__).resolve().parent
RAW = Path("/tmp/avito-model-plan/real_val/impressions")
FEATURES = Path("/tmp/avito-ml-cup-2026/prep-r01-output/features/val")
R02 = Path("/tmp/avito-fulltrain/results/train-r02")
OOF = Path("/tmp/avito-fulltrain/hypothesis-results/hypotheses-r02/h1")
FIT_END, TUNE_END = 1790110848, 1790233728
SEED, EPOCHS, BATCH, K = 666, 10, 128, 5
HIDDEN, CROSS = 32, 8
NAMES = (
    *(f"f{x}" for x in range(1, 6)), *(f"f{x}_feed_rank" for x in range(1, 6)),
    "embedding_cosine", "embedding_missing", "history_cosine_max", "history_cosine_mean",
    "history_category_id_count", "history_category_id_recency", "feed_category_count"
)


def checked_scores(path, raw, labels=True):
    src = pl.scan_parquet(path).join(raw.select(KEYS).lazy(), on=KEYS, how="semi")
    match = src.select(*KEYS, "target", "score") if labels else src.select(*KEYS, "score")
    pred = match.sort(KEYS).collect()
    expected = [*KEYS, *(["target"] if labels else [])]
    if not pred.select(expected).equals(raw.select(expected)) or not pred["score"].is_finite().all():
        raise ValueError(f"Corrupted score coverage or labels in {path}")
    return pred["score"].to_numpy()


def load_inputs(tree):
    source = pl.scan_parquet(sorted(RAW.glob("*.parquet"))).filter(pl.col("item_id").list.len() <= 50)
    frame = source.select(
        "feed_id", "user_id", "timestamp", "item_id", "target", "category_id",
        pl.col("history__category_id").list.len().alias("history_size"),
    ).explode("item_id", "target", "category_id").sort(KEYS).collect()
    prepared = (
        pl.scan_parquet(sorted(FEATURES.glob("*.parquet"))).filter(pl.col("feed_size") <= 50)
        .select(*KEYS, "target", *NAMES).sort(KEYS).collect()
    )
    if not prepared.select(*KEYS, "target").equals(frame.select(*KEYS, "target")):
        raise ValueError("Prepared short-feed keys or labels differ from raw")
    feed, item, target = (frame[k].to_numpy() for k in (*KEYS, "target"))
    ids, starts, sizes = np.unique(feed, return_counts=True, return_index=True)
    held = frame["timestamp"].to_numpy() > FIT_END
    stage = {"fit": ~held, "holdout": held}
    raw = np.empty((len(frame), 4), dtype=np.float32)
    rank = np.empty_like(raw)
    assets = {}
    for split, mask in stage.items():
        keys = frame.filter(mask).select(*KEYS, "target")
        candidates = [
            OOF / f"oof_nn_seed-{seed}.parquet" if split == "fit" else R02 / f"seed-{seed}/validation_predictions.parquet"
            for seed in SEEDS
        ]
        candidates.append(OOF / "oof_catboost.parquet" if split == "fit" else tree)
        for j, artifact in enumerate(candidates):
            score = checked_scores(artifact, keys, labels=not (j == 3 and split == "fit"))
            raw[mask, j] = score
            rank[mask, j] = ordinal(feed[mask], item[mask], score)
            assets[f"{split}-{j}"] = digest(artifact)
    base = ordinal(feed, item, rank[:, :3].sum(1))
    official = checked_scores(R02 / "ensemble-validation.parquet", frame.filter(held))
    np.testing.assert_array_equal(base[held], official)
    order = np.lexsort((item, -base, feed))
    index = order[starts[:, None] + np.arange(K)]
    n = sizes[:, None]
    token_rank = ((rank[index] - 0.5) / n[:, :, None]).astype(np.float32)
    anchor = ndtri((base[index] - 0.5) / n).astype(np.float32)
    normalized = np.empty((len(ids), K, 4), dtype=np.float32)
    gap = np.empty((len(ids), K, 4), dtype=np.float32)
    for i, (start, width) in enumerate(zip(starts, sizes)):
        values = raw[start:start+width]
        left, right = np.quantile(values, [0.1, 0.9], axis=0)
        scale = np.maximum(right - left, 0.001)
        normalized[i] = ((raw[index[i]] - np.median(values, axis=0)) / scale).clip(-8, 8)
        gap[i] = ((raw[index[i]] - raw[index[i, 0]]) / scale).clip(-8, 8)
    numerical = prepared.select(NAMES).to_numpy()[index].astype(np.float32)
    numerical[~np.isfinite(numerical)] = 0
    ranks_with_index = np.concatenate((token_rank, normalized, gap, numerical,
        np.broadcast_to(np.log1p(n)[..., None], (len(ids), K, 1)),
        np.broadcast_to(np.log1p(frame["history_size"].to_numpy()[starts])[:, None, None], (len(ids), K, 1)),
        (anchor - anchor[:, :1])[..., None]), axis=-1)

    meta = frame.select("feed_id", "user_id", "timestamp").unique().sort("feed_id")
    folds = pl.read_parquet(OOF / "folds.parquet").select("feed_id", "timestamp", "user_id", "fold", "user_group")
    grouped = meta.join(folds, on=["feed_id", "timestamp", "user_id"], how="left", validate="1:1", maintain_order="left")
    times = grouped["timestamp"].to_numpy()
    fit = times <= FIT_END
    group = grouped["user_group"].fill_null(-1).to_numpy()
    fold = grouped["fold"].fill_null(-1).to_numpy()
    users = grouped["user_id"].to_numpy().astype(np.int64)
    old_fit = fit.copy()
    fit &= ~(np.isin(users, users[~old_fit]) & (users > 0))
    actual_fold = pl.DataFrame({"group": group[old_fit], "fold": fold[old_fit]})
    if (fold[old_fit] < 0).any() or (fold[~old_fit] != -1).any() or (
        actual_fold.group_by("group").agg(pl.col("fold").n_unique())["fold"].max() != 1
    ):
        raise ValueError("H1 OOF does not use one common fold per fitting user")
    if np.intersect1d(users[fit & (users > 0)], users[(~old_fit) & (users > 0)]).size:
        raise ValueError("A chooser fitting user appears in holdout")
    discount = 1 / np.log2(np.arange(int(sizes.max())) + 2)
    npos = np.add.reduceat(target, starts).astype(np.int64)
    ideal = np.r_[0, np.cumsum(discount)][npos]
    if (ideal <= 0).any():
        raise ValueError("Official evaluation expects curated positive feeds")
    ys = target[index].astype(np.float64)
    ii, jj = np.triu_indices(K, k=1)
    exchange = ((ys[:, jj] - ys[:, ii]) * (discount[ii] - discount[jj]) / ideal[:, None])
    return {
        "x": ranks_with_index.astype(np.float32), "category": frame["category_id"].to_numpy()[index].astype(np.int64),
        "anchor": anchor, "gains": exchange.astype(np.float32), "pair_indices": (ii, jj),
        "fit": fit, "fold": fold, "group": group, "holdout": ~old_fit,
        "early": (times > FIT_END) & (times <= TUNE_END), "late": times > TUNE_END,
        "ids": ids, "users": np.where(users > 0, users, -ids.astype(np.int64) - 1), "index": index,
        "feed": feed, "item": item, "target": target, "base": base, "first": starts, "sizes": sizes,
        "dropped_fit_rows_for_matching_heldout_users": int((old_fit & ~fit).sum()), "assets": assets,
    }


class Chooser(nn.Module):
    def __init__(self, width, interaction):
        super().__init__()
        self.interaction = interaction
        self.category = nn.Embedding(128, 8, padding_idx=0)
        self.hidden = nn.Sequential(nn.Linear(width + 8, HIDDEN), nn.LayerNorm(HIDDEN), nn.GELU())
        self.query = nn.Linear(HIDDEN, CROSS, bias=False)
        self.key = nn.Linear(HIDDEN, CROSS, bias=False)
        self.point = nn.Linear(HIDDEN, 1, bias=False)
        nn.init.zeros_(self.query.weight)
        nn.init.zeros_(self.point.weight)

    def forward(self, x, category, anchor):
        z = self.hidden(torch.cat((x, self.category(category)), dim=-1))
        q, k = self.query(z), self.key(z)
        point = self.point(z).squeeze(-1) + (q*k).sum(-1) / CROSS**0.5
        score = anchor + 0.5 * point.tanh()
        logit = score[:, :, None] - score[:, None, :]
        if self.interaction:
            bilinear = q @ k.transpose(1, 2) / CROSS**0.5
            logit = logit + 0.5 * (bilinear - bilinear.transpose(1, 2)).tanh()
        return logit


def align(data, fit, hold):
    x, category, anchor, gains = (data[k] for k in ("x", "category", "anchor", "gains"))
    average, scale = x[fit].mean((0, 1)), x[fit].std((0, 1)).clip(1e-5)
    convert = lambda ids: tuple(torch.from_numpy(a) for a in (
        ((x[ids]-average)/scale).clip(-8, 8), category[ids], anchor[ids], gains[ids]
    ))
    return convert(fit), convert(hold)


def fit_branch(data, mode):
    ii, jj = data["pair_indices"]
    hold = np.flatnonzero(data["holdout"])
    predictions = []
    report = []
    for fold in range(3):
        fit = np.flatnonzero(data["fit"] & (data["fold"] != fold))
        exclusions = np.flatnonzero(data["fit"] & (data["fold"] == fold))
        if np.intersect1d(data["group"][fit], data["group"][exclusions]).size:
            raise ValueError("The chooser comparison did not preserve user groups")
        dataset, evaluation = align(data, fit, hold)
        torch.manual_seed(SEED+fold)
        model = Chooser(dataset[0].shape[-1], mode == "pair")
        steps = 0
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.03)
        rng = np.random.default_rng(SEED+fold)
        order = hashlib.sha256()
        loss_curve = []
        with torch.inference_mode():
            before = model(*evaluation[:3])
            start = evaluation[2]
            torch.testing.assert_close(before, start[:,:,None]-start[:,None,:], rtol=0, atol=0)
        for epoch in range(EPOCHS):
            permutation = rng.permutation(len(fit))
            order.update(data["ids"][fit[permutation]].tobytes())
            mean = 0.0
            for first in range(0, len(fit), BATCH):
                ids = permutation[first:first+BATCH]
                x, c, b, signed_gains = (tensor[ids] for tensor in dataset)
                score = model(x, c, b)
                loss = -(signed_gains * torch.sigmoid(-score[:,ii,jj])).sum(1).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite expected swap objective")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                steps += 1
                mean += len(ids) * float(loss.detach())
            loss_curve.append(mean/len(fit))
        model.eval()
        with torch.inference_mode():
            test = model(*evaluation[:3])
            torch.testing.assert_close(test, -test.transpose(1, 2), rtol=0, atol=1e-7)
            if mode == "point":
                expected = test[:,:,0].argsort(1,descending=True)
                actual = test.sigmoid().sum(2).argsort(1,descending=True)
                torch.testing.assert_close(expected, actual, rtol=0, atol=0)
            predictions.append(test.sigmoid().mean(2).numpy())  # Mean pair win probability for each candidate.
        report.append({"fit_feeds": len(fit), "excluded_fold_feeds": len(exclusions), "steps": steps,
                       "parameters":sum(parameter.numel() for parameter in model.parameters()), "fit_order_sha256": order.hexdigest(),
                       "final_expected_total_exchange_gain": -loss_curve[-1]})
    return np.mean(predictions,axis=0), report


def metrics(data, modes):
    y, index, base, feed = (data[k] for k in ("target", "index", "base", "feed"))
    mask, n = data["holdout"], len(base)
    kept = data["index"][mask]
    rank = {"identity": base.copy()}
    for name, probs in modes.items():
        order = np.argsort(-probs, axis=1, kind="stable")
        score = np.empty_like(base)
        score[:] = base
        score[np.take_along_axis(kept, order, axis=1)] = base[kept]
        rank[name] = score
    _, orig = per_feed_ndcg(feed, y, base)
    report = {}
    for wave in ("early", "late"):
        selected = data[wave]
        units = data["users"][selected]
        scores = {arm: per_feed_ndcg(feed,y,ranks)[1][selected] for arm,ranks in rank.items()}
        k = y[index][selected]
        core = len(k)
        discount = 1/np.log2(np.arange(int(data["sizes"].max()))+2)
        npos = np.add.reduceat(y,data["first"])[selected].astype(int)
        ideal = np.r_[0,discount.cumsum()][npos]
        oracle = ((np.sort(k,axis=1)[:,::-1]-k) @ discount[:K])/ideal
        # Check that every score outside the fixed envelope is identical.
        allowed = np.zeros(n,dtype=bool)
        allowed[kept] = True
        for value in rank.values():
            np.testing.assert_array_equal(value[~allowed],base[~allowed])
        report[wave] = {
            "feeds": core, "r02_ndcg": float(orig[selected].mean()),
            "positive_within_r02_top5": int((k.sum(1)>0).sum()),
            "oracle_top5_gain": float(oracle.mean()),
            "means": {name:float(values.mean()) for name,values in scores.items()},
            "comparisons": {
                f"{c}_vs_{b}":paired_statistics(scores[c]-scores[b],units)
                for c,b in (("pair","point"),("pair","identity"),("point","identity"))
            },
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catboost", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE/"results.json")
    args = parser.parse_args()
    started = time.monotonic()
    torch.set_num_threads(4)
    data = load_inputs(args.catboost)
    output, runs = {}, {}
    for mode in ("point", "pair"):
        output[mode], runs[mode] = fit_branch(data, mode)
    for a,b in zip(runs["point"],runs["pair"]):
        for k in ("fit_feeds", "steps","parameters","fit_order_sha256"):
            if a[k]!=b[k]:
                raise ValueError(f"Budget mismatch for {k}")
    report = {
        "protocol_sha256": digest(HERE/"protocol.json"), "source_artifact_hashes": data["assets"],
        "fit_feeds": int(data["fit"].sum()), "informative_fit_feeds": int((data["fit"]&(data["gains"]!=0).any(1)).sum()),
        "excluded_fit_feeds_with_later_user":data["dropped_fit_rows_for_matching_heldout_users"],
        "runs":runs,"evaluation":metrics(data,output),"cpu_seconds":time.monotonic()-started,
    }
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report["evaluation"]),flush=True)


if __name__ == "__main__":
    main()

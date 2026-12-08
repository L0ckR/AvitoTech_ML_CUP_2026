"""Fit a transitive top-pool choice signal on real randomized training labels."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FROZEN = Path("/tmp/avito-short-din-20261119/eval/pairs.npz")
CACHE = Path("/tmp/avito-goal-039-architecture/production-scores-894455fd3bf6.parquet")
CHECKPOINT = ROOT / "solution/history-neural-fulltrain-r02/seed-666/pretrained.pt"
IMPRESSIONS = Path("/tmp/avito-model-plan/real_val/impressions")
EXPECTED_CACHE = "4ecb0b0b0b97b603625f7744566492ce7ca62a32cda9e33091e50f8450886554"
EXPECTED_CHECKPOINT = "894455fd3bf6ba44fa7b86ba4db5e68c64e48be8c459b95f45d898977042fdc3"
PENALTY = 0.01
FOLD_SEED = 713359
ARMS = ("signal", "control", "star")
KEYS = ["feed_id", "item_id"]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_roster():
    spec = json.loads((HERE / "protocol.json").read_text())
    if sha(FROZEN) != spec["input_pairs_sha256"] or sha(CACHE) != EXPECTED_CACHE or sha(CHECKPOINT) != EXPECTED_CHECKPOINT:
        raise ValueError("Frozen proposal inputs or production source differ")
    # Deliberately do not read y, ideal or any target-dependent arrays.
    with np.load(FROZEN, allow_pickle=False) as f:
        return {k: f[k] for k in ("starts", "widths", "ids", "feed", "item", "owner", "first", "other",
                                   "candidates", "base", "wave", "clusters", "common")}


def training_labels(d):
    known = d["ids"][d["wave"] == 0]
    table = (
        pl.scan_parquet(sorted(IMPRESSIONS.glob("*.parquet")))
        .filter(pl.col("feed_id").is_in(pl.Series(known).implode()))
        .select("feed_id", "item_id", "target").explode("item_id", "target")
        .collect()
    )
    mask = np.isin(d["feed"], known)
    keys = pl.DataFrame({"feed_id": d["feed"][mask], "item_id": d["item"][mask]})
    frame = keys.join(table, on=KEYS, how="left", validate="1:1", maintain_order="left")
    if frame["target"].null_count() or len(frame) != len(table) or not np.isin(frame["target"], [0, 1]).all():
        raise ValueError("Missing or misaligned fit outcomes")
    y = np.full(len(mask), -1, dtype=np.int8)
    y[mask] = frame["target"].to_numpy()
    return y


def candidate_features(d):
    # In the frozen common design: three group features, then incumbent, challenger
    # and difference for each block (23 NN/numeric columns, 4 tree columns).
    common = d["common"]
    if common.shape[1] != 84:
        raise ValueError("Incompatible first-stage design")
    def unpack(x):
        return np.column_stack((x[:, :3], x[:, 3:6]))

    nn_leader, nn_other = unpack(common[:, 3:26]), unpack(common[:, 26:49])
    tree_leader, tree_other = common[:, 72:76], common[:, 76:80]
    logrank = np.full((len(d["feed"]), 5), np.nan)
    normalized = logrank.copy()
    for idx, nn, tree in [(d["first"], nn_leader, tree_leader), (d["other"], nn_other, tree_other)]:
        logrank[idx] = np.column_stack((nn[:, :3], tree[:, :2]))
        normalized[idx] = np.column_stack((nn[:, 3:], tree[:, 2:]))
    pool = d["candidates"]
    if not (np.isfinite(logrank[pool]).all() and np.isfinite(normalized[pool]).all()):
        raise ValueError("A frozen candidate lacks an input score")
    first_ranks = np.rint(np.exp(logrank[pool, :3]))
    # Ranks are 1-indexed from the top. r02 was defined by the three-seed rank sum.
    leader = d["first"][np.r_[True, np.diff(d["owner"]) != 0]]
    mean_rank_cost = np.full(len(d["feed"]), np.inf)
    mean_rank_cost[pool] = first_ranks.sum(axis=1)
    if np.any(mean_rank_cost[d["other"]] < mean_rank_cost[d["first"]]):
        raise ValueError("Recovered first-level ranks violate the frozen r02 ordering")
    row_width = np.repeat(d["widths"], d["widths"])
    anchor_rank = row_width - d["base"] + 1
    if not np.all(anchor_rank[leader] == 1):
        raise ValueError("Anchor is not the top candidate")
    base = np.column_stack((-np.log(anchor_rank), 1 / anchor_rank, -logrank, np.exp(-logrank), normalized))
    keys = pl.DataFrame({"feed_id": d["feed"], "item_id": d["item"]})
    prod = keys.join(pl.read_parquet(CACHE, columns=[*KEYS, "score"]), on=KEYS, how="left",
                     validate="1:1", maintain_order="left")
    scores = prod["score"].to_numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Unmatched production key")
    rank = np.empty(len(scores), dtype=int)
    norm = np.empty(len(scores))
    for start, width in zip(d["starts"], d["widths"]):
        group = slice(start, start + width)
        block = scores[group]
        order = np.lexsort((d["item"][group], -block))
        rank[start + order] = np.arange(1, 1 + width)
        low, med, high = np.quantile(block, [0.1, 0.5, 0.9])
        norm[group] = np.clip((block - med) / max(high - low, .001), -8, 8)
    return base, np.column_stack((base, -np.log(rank), 1 / rank, norm))


def all_training_pairs(d, y):
    split = np.flatnonzero(np.diff(d["owner"])) + 1
    owner, first, second = [], [], []
    for leads in np.split(np.arange(len(d["owner"])), split):
        group = d["owner"][leads[0]]
        if d["wave"][group] != 0:
            continue
        candidate = np.r_[d["first"][leads[0]], d["other"][leads]]
        a, b = np.triu_indices(len(candidate), k=1)
        owner.extend([group] * len(a))
        first.extend(candidate[a])
        second.extend(candidate[b])
    owner, first, second = map(np.asarray, (owner, first, second))
    if not (y[first].min() >= 0 and y[second].min() >= 0):
        raise ValueError("Training pairs must have observed fit labels")
    return owner, first, second


def equal_weights(owner):
    return 1 / np.bincount(owner)[owner]


def fit_linear(x, y, w, symmetric_utility):
    w = w / w.sum()
    center = np.zeros(x.shape[1]) if symmetric_utility else w @ x
    centered = x - center
    scale = np.sqrt(w @ (centered ** 2)).clip(min=.05)
    design = centered / scale
    if not symmetric_utility:
        design = np.column_stack((design, np.ones(len(design))))
    penalize = np.ones(design.shape[1])
    if not symmetric_utility:
        penalize[-1] = 0
    def objective(theta):
        pred = design @ theta
        loss = w @ (np.logaddexp(0., pred) - y * pred)
        reg = PENALTY * penalize * theta
        return loss + .5 * theta @ reg, design.T @ (w * (expit(pred) - y)) + reg
    model = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B",
                     options={"maxiter": 400, "ftol": 1e-12})
    if not model.success:
        raise RuntimeError(model.message)
    if symmetric_utility:
        return model.x / scale, 0.
    beta = model.x[:-1] / scale
    return beta, model.x[-1] - center @ beta


def designs(x, a, b):
    delta = x[b] - x[a]
    return delta, np.column_stack(((x[b] + x[a]) * .5, np.abs(delta)))


def group_folds(d):
    fold = np.full(len(d["ids"]), -1)
    fit = d["wave"] == 0
    clusters, inv = np.unique(d["clusters"][fit], return_inverse=True)
    assignment = np.random.default_rng(FOLD_SEED).permutation(len(clusters)) % 5
    fold[fit] = assignment[inv]
    return fold


def run(output, weighting, receipt_path):
    d = load_roster()
    y = training_labels(d)
    base, extra = candidate_features(d)
    index, a, b = all_training_pairs(d, y)
    count = len(d["ids"])
    leader = d["first"][np.r_[True, np.diff(d["owner"]) != 0]]
    fold = group_folds(d)
    pred = pl.DataFrame({"feed_id": d["ids"][d["owner"]], "leader_id": d["item"][d["first"]],
                         "challenger_id": d["item"][d["other"]], "oof_fold": fold[d["owner"]]})
    counts, weights_report = {}, {}
    for arm in ARMS:
        x = base if arm == "control" else extra
        included = a == leader[index] if arm == "star" else np.ones(len(index), bool)
        owners = index[included]
        ta, tb = a[included], b[included]
        diff = y[tb] - y[ta]
        pref, hinge = designs(x, ta, tb)
        downstream_pref, downstream_hinge = designs(x, d["first"], d["other"])
        counts[arm] = {"pairs": len(owners), "discordant_pairs": int(sum(diff != 0)),
                       "feeds_with_discordance": len(np.unique(owners[diff != 0])), "n_candidate_features": x.shape[1]}
        results = np.full(len(d["owner"]), np.nan)
        for k in [0, 1, 2, 3, 4, -1]:
            fitting = fold[owners] != k
            where = fold[d["owner"]] == k
            nt = fitting & (diff != 0)
            all_weights = equal_weights(owners[fitting])
            if weighting == "coherent":
                # Condition the same pair-sampling distribution used by the discordance model.
                direction_weights = all_weights[diff[fitting] != 0]
            else:
                direction_weights = equal_weights(owners[nt])
            beta, _ = fit_linear(pref[nt], (diff[nt] > 0).astype(float), direction_weights, True)
            gamma, constant = fit_linear(hinge[fitting], (diff[fitting] != 0).astype(float),
                                         all_weights, False)
            win = 2 * expit(downstream_pref[where] @ beta) - 1
            dis = expit(downstream_hinge[where] @ gamma + constant)
            results[where] = win * dis
            if k == -1:
                weights_report[arm] = {"utility_beta": beta.tolist(), "discordance_beta": gamma.tolist(),
                                       "discordance_intercept": float(constant)}
        if not np.isfinite(results).all() or (np.abs(results) > 1).any():
            raise ValueError("Each frozen pair must have one bounded prediction")
        pred = pred.with_columns(pl.Series(arm, results))
    if (count != 5975 or len(pred) != 24256 or counts["signal"]["discordant_pairs"] != 7005
            or counts["star"]["discordant_pairs"] != 3111):
        raise ValueError("Unexpected frozen roster or label pairing counts")
    output.parent.mkdir(parents=True, exist_ok=True)
    pred.write_parquet(output, compression="zstd")
    receipt = {"frozen_sha256": sha(FROZEN), "source_sha256": sha(Path(__file__)),
               "production_scores_sha256": sha(CACHE), "production_checkpoint_sha256": sha(CHECKPOINT),
               "oof_fold_seed": FOLD_SEED, "source_order": ["nn666", "nn42", "nn2026", "CatBoost", "LightGBM"],
               "features": "minus log and reciprocal r02 rank; five negative log ranks, five reciprocal ranks, five centered robust scores; where applicable, pre-adaptation negative log rank, reciprocal rank and centered robust score",
               "normalization": "weighted RMS for signed differences, weighted centering/SD for symmetric features; min scale .05",
               "l2": PENALTY, "weighting": ("uniform feed, uniform pair; conditional preference inherits pair weights"
                                            if weighting == "coherent" else "equal total per feed per likelihood"),
               "weighting_mode": weighting,
               "oof_fit_feeds_per_validation_fold": np.bincount(fold[fold >= 0]).tolist(),
               "arms": counts, "all_fit_coefficients": weights_report, "predictions_sha256": sha(output)}
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weighting", choices=("original", "coherent"), default="original")
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    default_folder = HERE / "coherent" if args.weighting == "coherent" else HERE
    run(args.output, args.weighting, args.receipt or default_folder / "training.json")

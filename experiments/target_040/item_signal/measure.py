"""Check peer-shrunk item response on the persisted randomized validation predictions."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import ndtri

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / "solution/history-neural-fulltrain-r02/ensemble-validation.parquet"
META = ROOT / "research/feature_discovery_20261117/screening_features.parquet"
ITEMS = ROOT / "solution/item_priors.parquet"
COUNTS = ROOT / "research/prior_expansion_20261117/candidate_item_priors64.parquet"
REPLAY = ROOT / "experiments/neural_fulltrain_20261117/comparison-r02/results.json"
KEY = ["feed_id", "item_id"]


def layout(ids):
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    return starts, np.diff(np.r_[starts, len(ids)])


def gain(scores, feeds, labels):
    order = np.lexsort((labels, -scores.astype("f4"), feeds))
    starts, sizes = layout(feeds[order])
    pos = np.arange(len(order)) - np.repeat(starts, sizes)
    discount = 1 / np.log2(np.arange(2, sizes.max() + 2))
    ideal = np.r_[0, np.cumsum(discount)][np.add.reduceat(labels[order], starts, dtype=np.int64)]
    assert np.all(ideal > 0)
    return np.add.reduceat(labels[order] * discount[pos], starts) / ideal


def signal(frame, fit):
    table = pq.read_table(COUNTS).to_pandas().set_index("item_id", verify_integrity=True)
    history = pq.read_table(ITEMS, columns=["item_id", "item_log_history_users"]).to_pandas()
    history = history.set_index("item_id", verify_integrity=True)["item_log_history_users"]
    table["audience"] = np.rint(np.expm1(history.reindex(table.index).fillna(0))).astype("i8")
    table["size"] = np.floor(np.log2(1 + table.views64)).clip(0, 15).astype(int)
    table["buyers"] = np.floor(np.log2(1 + table.audience)).clip(0, 15).astype(int)
    table["peer"] = table["size"] * 16 + table["buyers"]
    # Assign item folds by a deterministic mixed integer hash. Peers can only
    # contribute if their ID was already present in the calibration slates.
    item = table.index.to_numpy(dtype="u8")
    fold = ((item * np.uint64(11400714819323198485)) >> 32) % 5
    known = table.index.isin(frame.loc[fit, "item_id"].unique())
    observed = table.positives64.to_numpy()
    exposure = table.expected64.to_numpy()
    unique_ids = table.index
    means = np.ones(len(table))
    for held in range(5):
        train = known & (fold != held)
        test = fold == held
        group = table.peer.to_numpy()
        success = np.bincount(group[train], weights=observed[train], minlength=256)
        expected = np.bincount(group[train], weights=exposure[train], minlength=256)
        means[test] = ((success + 20) / (expected + 20))[group[test]]
    # Position-adjusted relative intensity with a prior exposure of two
    # expected actions. Zero-observation candidate IDs receive identical priors.
    flat = np.log((observed + 2) / (exposure + 2))
    conditional = np.log((observed + 2 * means) / (exposure + 2))
    features = pd.DataFrame({"flat": flat, "peer_difference": conditional - flat}, index=unique_ids)
    aligned = features.reindex(frame.item_id).fillna(0)
    return aligned.to_numpy(), int(known.sum()), int(np.count_nonzero(frame.item_id.isin(unique_ids)))


def train(x, fit, feeds, label):
    xf = x[fit]
    starts, sizes = layout(feeds[fit])
    y = label[fit] / np.repeat(np.add.reduceat(label[fit], starts), sizes)
    scale = xf.std(axis=0).clip(0.0001)
    # The same penalty and loss apply to both controls and the new feature.
    def objective(w):
        z = xf @ w
        prob = np.exp(z - np.repeat(np.maximum.reduceat(z, starts), sizes))
        prob /= np.repeat(np.add.reduceat(prob, starts), sizes)
        ridge = 0.01 * scale[1:] ** 2
        value = -np.dot(y, np.log(prob)) / len(starts) + np.dot(ridge, w[1:] ** 2) / 2
        grad = xf.T @ (prob - y) / len(starts)
        grad[1:] += ridge * w[1:]
        return value, grad

    solution = minimize(objective, np.r_[1.0, np.zeros(x.shape[1] - 1)], jac=True,
                        bounds=[(0.05, 8)] + [(-8, 8)] * (x.shape[1] - 1), method="L-BFGS-B")
    assert solution.success, solution.message
    return x @ solution.x, solution.x.tolist()


def interval(delta, users, feeds):
    clusters = np.where(users > 0, users.astype("i8"), -feeds.astype("i8") - 1)
    _, ix = np.unique(clusters, return_inverse=True)
    sizes = np.bincount(ix)
    sums = np.bincount(ix, weights=delta)
    rng = np.random.default_rng(20261122)
    draws = []
    for _ in range(40):
        boot = rng.integers(len(sizes), size=(100, len(sizes)))
        draws.extend(sums[boot].sum(axis=1) / sizes[boot].sum(axis=1))
    return {"delta": float(delta.mean()), "ci95": np.quantile(draws, [0.025, 0.975]).tolist()}


def main():
    base = pq.read_table(BASE).to_pandas()
    meta = pq.read_table(META, columns=KEY + ["user_id", "timestamp", "target", "tuning"]).to_pandas()
    frame = base.merge(meta, on=KEY + ["target", "tuning"], how="inner", validate="one_to_one")
    frame.sort_values(KEY, inplace=True, ignore_index=True)
    assert len(frame) == len(base) == len(meta) == 662210
    feeds = frame.feed_id.to_numpy()
    y = frame.target.to_numpy(dtype="i8")
    starts, sizes = layout(feeds)
    tune = frame.tuning.to_numpy()
    timestamp = frame.timestamp.to_numpy()
    users = frame.user_id.to_numpy()
    cutoff = int(np.median(timestamp[starts][tune[starts]]))
    early_fit = tune & (timestamp < cutoff)
    fit = early_fit & ~((users > 0) & np.isin(users, np.unique(users[~early_fit])))
    assert timestamp[fit].max() < timestamp[tune & ~early_fit].min()
    source, known, covered = signal(frame, fit)
    rank = frame.score.to_numpy()
    anchor = ndtri((rank - 0.5) / np.repeat(sizes, sizes))
    assert np.isfinite(anchor).all()
    scores, weights = {"base": rank}, {}
    for name, columns in [("flat", 1), ("peer", 2)]:
        scores[name], weights[name] = train(np.column_stack([anchor, source[:, :columns]]), fit, feeds, y)
    waves = {}
    for wave, mask in [("early_holdout", tune & ~early_fit), ("late", ~tune)]:
        st, _ = layout(feeds[mask])
        per_feed = {name: gain(s[mask], feeds[mask], y[mask]) for name, s in scores.items()}
        diffs = {"peer_vs_" + name: interval(per_feed["peer"] - per_feed[name], users[mask][st], feeds[mask][st])
                 for name in ("base", "flat")}
        waves[wave] = {"feeds": len(st), "rows": int(mask.sum()), "metrics": {k: float(v.mean()) for k,v in per_feed.items()},
                       "paired_user_bootstrap": diffs}
    archive = json.loads(REPLAY.read_text())["metrics"]
    reference = next(v for k,v in archive.items() if abs(v["late"]["ndcg"] - 0.379240) < 0.000001)
    for key, mask in [("tuning", tune), ("late", ~tune)]:
        np.testing.assert_allclose(gain(rank[mask], feeds[mask], y[mask]).mean(), reference[key]["ndcg"], atol=1e-12, rtol=0)
    paths = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in [BASE,META,ITEMS,COUNTS,Path(__file__)]}
    result = {"inputs_sha256": paths, "split_timestamp": cutoff, "fit_feeds": int(fit[starts].sum()),
              "calibration_catalog_items": known, "covered_rows": covered, "weights": weights, "waves": waves}
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(waves, indent=2))


if __name__ == "__main__":
    main()

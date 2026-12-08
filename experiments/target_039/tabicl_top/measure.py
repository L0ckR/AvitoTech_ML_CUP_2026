"""Run an in-context tabular model on the fixed top five of short Avito feeds."""

import argparse
import json
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score
from tabicl import TabICLClassifier

from experiments.neural_fulltrain_20261117.compare import digest, paired_bootstrap, per_feed_ndcg
from experiments.target_039.strong_architecture.measure_graph import FIELDS, data

SEED = 846
TOP = 5
FIT_FEEDS = 1_600
CHECKPOINT_SHA256 = "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"
X_NAMES = (*FIELDS, "r02_seed666_rank", "r02_seed42_rank", "r02_seed2026_rank", "item_norm",
           "r02_mean_rank", "gap_from_first", "feed_size", "shortlist_position")


def shortlist(common, meta):
    anchors = common["anchor"].numpy()
    valid = ~common["padding"].numpy()
    cols = np.argsort(-np.where(valid, anchors, -np.inf), axis=1, kind="stable")[:, :TOP]
    feed_rows = np.arange(len(cols))[:, None]
    feeds = valid.sum(1)
    if feeds.min() < TOP or feeds.max() > 50:
        raise ValueError("Unexpected short-feed coverage")
    chosen = anchors[feed_rows, cols]
    inputs = np.concatenate((
        common["x"].numpy()[feed_rows, cols, :len(FIELDS) + 4],
        np.stack((chosen, chosen[:, :1] - chosen,
                  np.broadcast_to(feeds[:, None], chosen.shape),
                  np.broadcast_to(np.arange(1, TOP + 1), chosen.shape)), axis=-1),
    ), axis=-1).astype(np.float32)
    lookup = np.full(valid.shape, -1, dtype=np.int64)
    lookup[meta["row_group"], meta["position"]] = np.arange(len(meta["feed"]))
    rows = lookup[feed_rows, cols]
    expected_ranks = feeds[:, None] - np.arange(TOP)
    np.testing.assert_array_equal(meta["base"][rows], expected_ranks)
    return inputs, rows


def reorder(base, rows, probability):
    if rows.shape != probability.shape or not np.isfinite(probability).all():
        raise ValueError("Expected one finite score per shortlisted item")
    orders = np.argsort(-probability, axis=1, kind="stable")
    output = base.copy()
    output[np.take_along_axis(rows, orders, axis=1)] = base[rows]
    return output


def shortlist_diagnostics(labels, probability):
    pairs = labels[:, :, None] > labels[:, None, :]
    count = pairs.sum(axis=(1, 2))
    valid = count > 0
    difference = probability[:, :, None] - probability[:, None, :]
    credit = (difference > 0) + 0.5 * (difference == 0)
    top = probability.argmax(axis=1)
    return {
        "head_positive_rate": float(labels[np.arange(len(labels)), top].mean()),
        "balanced_within_shortlist_pair_accuracy": float(((credit * pairs).sum(axis=(1, 2))[valid] / count[valid]).mean()),
        "pair_informative_feeds": int(valid.sum()),
    }


def assess(meta, indices, rows, probability, labels):
    scores = {key: reorder(meta["base"], rows[indices], values) for key, values in probability.items()}
    ndcg = {}
    for key, score in {"r02": meta["base"], **scores}.items():
        feeds, ndcg[key] = per_feed_ndcg(meta["feed"], meta["y"], score)
        np.testing.assert_array_equal(feeds, meta["ids"])
    result = {}
    for wave, all_feeds in (("early", 2069), ("late", 4811)):
        mask = meta[wave]
        hit = mask[indices]
        contrasts = {}
        for a, b in (("tabicl", "r02"), ("tabicl", "boost"), ("boost", "r02")):
            delta = (ndcg[a] - ndcg[b])[mask]
            estimates = paired_bootstrap(delta, meta["units"][mask])
            estimates["whole_slice_delta_ndcg"] = float(delta.sum() / all_feeds)
            contrasts[f"{a}_vs_{b}"] = estimates
        result[wave] = {
            "short_feeds": int(mask.sum()),
            "ndcg": {name: float(arr[mask].mean()) for name, arr in ndcg.items()},
            "comparisons": contrasts,
            "shortlist_diagnostics": {
                "r02": shortlist_diagnostics(labels[hit], -np.broadcast_to(np.arange(TOP), labels[hit].shape)),
                **{name: shortlist_diagnostics(labels[hit], arr[hit]) for name, arr in probability.items()},
            },
            "binary_diagnostics": {name: {"log_loss": float(log_loss(labels[hit].ravel(), arr[hit].ravel())),
                                           "roc_auc": float(roc_auc_score(labels[hit].ravel(), arr[hit].ravel()))}
                                   for name, arr in probability.items()},
        }
    return result


def main(args):
    if digest(args.checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("The supplied checkpoint differs from the published TabICLv2 classifier")
    torch.set_num_threads(args.threads)
    common, _, meta, coverage = data()
    inputs, rows = shortlist(common, meta)
    train_feeds = np.flatnonzero(meta["fit"])
    fit = np.sort(np.random.default_rng(SEED).choice(train_feeds, size=FIT_FEEDS, replace=False))
    withheld = np.flatnonzero(meta["early"] | meta["late"])
    expected = (3120, 844, 2015)
    found = tuple(int(meta[wave].sum()) for wave in ("fit", "early", "late"))
    if found != expected:
        raise ValueError(f"Expected {expected} short validation feeds, got {found}")
    x = inputs[fit].reshape(-1, len(X_NAMES))
    y = meta["y"][rows[fit]].astype(np.int8).ravel()
    query = inputs[withheld].reshape(-1, len(X_NAMES))
    labels = meta["y"][rows[withheld]].astype(np.int8)
    start = time.monotonic()
    boost = HistGradientBoostingClassifier(max_iter=160, max_leaf_nodes=31, min_samples_leaf=35,
                                          l2_regularization=0.5, early_stopping=False, random_state=SEED)
    boost.fit(x, y)
    predicted = {"boost": boost.predict_proba(query)[:, 1].reshape(-1, TOP)}
    print(json.dumps({"phase": "boost_complete", "seconds": time.monotonic() - start}), flush=True)
    transformer = TabICLClassifier(n_estimators=1, batch_size=1, model_path=args.checkpoint,
                                   allow_auto_download=False, device="cpu", use_amp=False,
                                   kv_cache=True, n_jobs=args.threads, random_state=SEED)
    transformer.fit(x, y)
    print(json.dumps({"phase": "tabicl_context_ready", "seconds": time.monotonic() - start}), flush=True)
    chunk_probabilities = []
    for offset in range(0, len(query), 2048):
        chunk_probabilities.append(transformer.predict_proba(query[offset:offset + 2048])[:, 1])
        print(json.dumps({"phase": "tabicl_predict", "rows": min(len(query), offset + 2048),
                          "seconds": time.monotonic() - start}), flush=True)
    predicted["tabicl"] = np.concatenate(chunk_probabilities).reshape(-1, TOP)
    result = {
        "checkpoint_sha256": CHECKPOINT_SHA256, "versions": {p: version(p) for p in ("tabicl", "torch", "scikit-learn")},
        "features": list(X_NAMES), "fit_feeds": len(fit), "fit_candidates": len(y),
        "shortlist": TOP, "fit_positive_fraction": float(y.mean()), "seed": SEED,
        "score_artifact_sha256": coverage["score_artifact_sha256"],
        "evaluation": assess(meta, withheld, rows, predicted, labels),
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=5)
    main(parser.parse_args())

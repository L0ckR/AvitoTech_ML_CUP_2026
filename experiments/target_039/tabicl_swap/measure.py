"""Regress the exact effect of one top-one swap with a pretrained tabular model."""

import argparse
import json
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from tabicl import TabICLRegressor

from experiments.neural_fulltrain_20261117.compare import digest, paired_bootstrap, per_feed_ndcg
from experiments.target_039.tabicl_top.measure import SEED, TOP, X_NAMES, data, shortlist

CHECKPOINT = "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a"
GAIN = (1 - 1 / np.log2(np.arange(3, TOP + 2))).astype(np.float32)


def pair_features(values):
    head, alternative = values[:, :1, :], values[:, 1:, :]
    return np.concatenate((alternative - head, (alternative + head) * 0.5), axis=-1)


def gain_from_relevance(values):
    return (values[:, 1:] - values[:, :1]) * GAIN


def choose_swap(base, rows, expected_gain):
    if expected_gain.shape != (len(rows), TOP - 1) or not np.isfinite(expected_gain).all():
        raise ValueError("Each feed needs four finite swap estimates")
    chosen = np.column_stack((np.zeros(len(rows)), expected_gain)).argmax(axis=1)
    alternative = rows[np.arange(len(rows)), chosen]
    head = rows[:, 0]
    output = base.copy()
    output[head], output[alternative] = base[alternative], base[head]
    return output, chosen


def predict(checkpoint, inputs, target, query, threads, name):
    model = TabICLRegressor(n_estimators=1, batch_size=1, model_path=checkpoint, allow_auto_download=False,
                            device="cpu", use_amp=False, kv_cache=True, n_jobs=threads, random_state=SEED)
    width = inputs.shape[-1]
    start = time.monotonic()
    model.fit(inputs.reshape(-1, width), target.ravel())
    print(json.dumps({"phase": "context_ready", "model": name, "rows": target.size,
                      "seconds": time.monotonic() - start}), flush=True)
    flat = query.reshape(-1, width)
    values = np.concatenate([model.predict(flat[offset:offset + 2048]) for offset in range(0, len(flat), 2048)])
    print(json.dumps({"phase": "prediction_ready", "model": name, "rows": len(values),
                      "seconds": time.monotonic() - start}), flush=True)
    return values.reshape(query.shape[:-1])


def evaluate(meta, rows, held, model_gains, true_gains):
    all_gains = {**model_gains, "oracle": true_gains}
    base = meta["base"]
    original = per_feed_ndcg(meta["feed"], meta["y"], base)[1]
    observed, diagnostics = {"r02": original}, {}
    for name, estimate in all_gains.items():
        score, action = choose_swap(base, rows[held], estimate)
        keys, values = per_feed_ndcg(meta["feed"], meta["y"], score)
        np.testing.assert_array_equal(keys, meta["ids"])
        realized = np.column_stack((np.zeros(len(held)), true_gains))[np.arange(len(held)), action]
        np.testing.assert_allclose((values - original)[held], realized, rtol=0, atol=8e-8)
        diagnostics[name] = action, realized
        observed[name] = values
    pairs = (("pair", "r02"), ("point", "r02"), ("pair", "point"), ("oracle", "r02"))
    result = {}
    for split, size in (("early", 2069), ("late", 4811)):
        mask = meta[split]
        chosen = mask[held]
        tests = {}
        for a, b in pairs:
            delta = (observed[a] - observed[b])[mask]
            row = paired_bootstrap(delta, meta["units"][mask])
            row["whole_slice_delta_ndcg"] = float(delta.sum() / size)
            tests[f"{a}_vs_{b}"] = row
        result[split] = {
            "short_feeds": int(chosen.sum()), "ndcg": {name: float(v[mask].mean()) for name, v in observed.items()},
            "comparisons": tests,
            "swap_counts": {name: {"swapped": int((act[chosen] > 0).sum()),
                                   "improved": int((actual[chosen] > 0).sum()),
                                   "degraded": int((actual[chosen] < 0).sum()),
                                   "keep_only_true_improvements_whole_slice":
                                       float(np.maximum(actual[chosen], 0).sum() / size)}
                            for name, (act, actual) in diagnostics.items()},
        }
    return result


def main(args):
    if digest(args.checkpoint) != CHECKPOINT:
        raise ValueError("The checkpoint does not match the public TabICLv2 regressor")
    torch.set_num_threads(args.threads)
    common, _, meta, coverage = data()
    inputs, rows = shortlist(common, meta)
    fits = np.flatnonzero(meta["fit"])
    held = np.flatnonzero(meta["early"] | meta["late"])
    if (len(fits), len(held)) != (3120, 2859):
        raise ValueError("Short feed coverage changed")
    # Normalization includes all positives of the full short feed, even beyond the shortlist.
    positives = np.bincount(meta["row_group"], weights=meta["y"]).astype(np.int64)
    if positives.min() < 1:
        raise ValueError("Expected at least one positive in each curated feed")
    ideal = np.r_[0.0, (1 / np.log2(np.arange(2, positives.max() + 2))).cumsum()]
    target = (meta["y"][rows] / ideal[positives, None]).astype(np.float32)
    point = predict(args.checkpoint, inputs[fits], target[fits], inputs[held], args.threads, "point")
    pair = predict(args.checkpoint, pair_features(inputs[fits]), gain_from_relevance(target[fits]),
                   pair_features(inputs[held]), args.threads, "pair")
    result = {
        "checkpoint_sha256": CHECKPOINT, "tabicl_version": version("tabicl"), "seed": SEED,
        "fit_feeds": len(fits), "point_context_rows": len(fits) * TOP, "pair_context_rows": len(fits) * (TOP - 1),
        "single_candidate_features": list(X_NAMES), "score_artifact_sha256": coverage["score_artifact_sha256"],
        "evaluation": evaluate(meta, rows, held, {"point": gain_from_relevance(point), "pair": pair},
                               gain_from_relevance(target[held])),
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--threads", type=int, default=6)
    main(cli.parse_args())

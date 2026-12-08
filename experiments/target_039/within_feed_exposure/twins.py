"""Within-slate near twins as an empirical overlap check for production position correction."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

F = [f"f{k}" for k in range(1, 6)]
LISTS = ["item_id", "item_id__embedding_idx", "category_id", "pos", "target", *F, "user_embedding"]
THRESHOLDS = (0.97, 0.98, 0.99)
TOL = np.asarray([.15, .15, .15, .10, .15], np.float32)
SAMPLE = 512
CUT = 1789344000
SEED = 25673


def unit(values):
    return values / np.linalg.norm(values, axis=-1, keepdims=True).clip(1e-8)


def features(ids, indexes, category, pos, target, numeric, profile, vectors):
    have = (np.asarray(ids) > 0) & (np.asarray(indexes) >= 0)
    category, pos, target = map(np.asarray, [category, pos, target])
    edge = pos.max() - 2 if pos.max() < 30 else pos.max()
    have &= pos != edge
    positive = np.flatnonzero(have & (target > 0))
    negative = np.flatnonzero(have & (target == 0))
    if not len(positive) or not len(negative):
        return {}
    x = unit(vectors[np.maximum(indexes, 0)].astype(np.float32))
    similar = x[positive] @ x[negative].T
    base = np.asarray(numeric, dtype=np.float32).T
    diffs = np.abs(base[positive, None, :] - base[negative, :][None, :, :])
    compare = ((diffs <= TOL).all(axis=2)
               & (category[positive, None] == category[negative])
               & (np.asarray(ids)[positive, None] != np.asarray(ids)[negative])
               & (pos[positive, None] != pos[negative]))
    if not compare.any():
        return {}

    profile = unit(np.asarray(profile, dtype=np.float32))
    positions_between = np.maximum(pos[positive, None], pos[negative])
    anchored = positions_between < np.max(np.where(target > 0, pos, -1))

    def choice(allowed):
        choices = np.argwhere(compare & allowed)
        if len(choices) == 0:
            return None
        first = np.argmax(similar[choices[:, 0], choices[:, 1]])
        i, j = choices[first]
        a, b = positive[i], negative[j]
        earlier, later = (a, b) if pos[a] < pos[b] else (b, a)
        label = target[earlier]
        delta_cosine = (x[earlier] - x[later]) @ profile
        delta_fields = base[earlier] - base[later]
        return [
            int(label), int(category[a]), float(similar[i, j]), int(pos[earlier]), int(pos[later]), len(ids),
            int(pos.max()), float(delta_cosine), *[float(f) for f in delta_fields],
        ]

    return {
        "all": choice(similar >= THRESHOLDS[0]),
        "anchored": choice((similar >= THRESHOLDS[0]) & anchored),
        "anchored_distant": choice((.65 <= similar) & (similar <= .90) & anchored),
    }


def gather(records, embeddings):
    meta = json.loads((embeddings / "data.meta").read_text())
    vectors = np.memmap(embeddings / "data.memmap", dtype=meta["dtype"], shape=tuple(meta["shape"]), mode="r")
    stats = [defaultdict(list), defaultdict(list)]
    feeds = [0, 0]
    for i, name in enumerate(sorted(records), 1):
        path = records[name]["path"]
        for j, expr in enumerate((pl.col("timestamp") < CUT, pl.col("timestamp") >= CUT)):
            frame = (pl.scan_parquet(path).filter(expr)
                     .select("feed_id", "timestamp", "user_id", *LISTS)
                     .sort(pl.col("feed_id").hash(seed=SEED), "feed_id").head(SAMPLE).collect())
            feeds[j] += frame.height
            for feed, _, user, ids, ix, category, pos, target, *v in frame.iter_rows():
                numeric, profile = v[:-1], v[-1]
                if len(pos) < 2:
                    continue
                pair = features(ids, ix, category, pos, target, numeric, profile, vectors)
                for kind, values in pair.items():
                    if values is not None:
                        stats[j][kind].append([user if user > 0 else -feed-1, *values])
        if i % 16 == 0 or i == len(records):
            print("Read parts", i, "eligible", [len(s["anchored"]) for s in stats], flush=True)
    return feeds, [{k: np.asarray(v) for k, v in s.items()} for s in stats]


def cluster_interval(values, group, seed=33):
    uniq, index = np.unique(group, return_inverse=True)
    counts = np.bincount(index)
    totals = np.bincount(index, weights=values)
    draws = []
    rng = np.random.default_rng(seed)
    for _ in range(3000):
        sampled = rng.integers(0, len(uniq), len(uniq))
        draws.append(totals[sampled].sum() / counts[sampled].sum())
    return np.quantile(draws, [0.025, 0.975]).tolist()


def summarize(pairs, feed_counts):
    result = {}
    for wave, data, feeds in zip(("fit", "held"), pairs, feed_counts, strict=True):
        result[wave] = {}
        for arm, fit in data.items():
            out = {}
            for threshold in (THRESHOLDS if arm != "anchored_distant" else (.65,)):
                take = fit[fit[:, 3] >= threshold]
                if len(take) >= 2:
                    labels = take[:, 1]
                    out[str(threshold)] = {
                        "pairs": len(take),
                        "eligible_feed_fraction": len(take) / feeds,
                        "earlier_positive": float(labels.mean()),
                        "earlier_positive_ci95": cluster_interval(labels, take[:, 0]),
                        "median_cosine": float(np.median(take[:, 3])),
                        "median_pos_gap": float(np.median(take[:, 5]-take[:, 4])),
                        "median_f1_f2_f3_abs_gap": float(np.median(np.abs(take[:, 9:12]).sum(1))),
                    }
            result[wave][arm] = out
    return result


def fit_logistic(train, y):
    penalty = 0.01

    def loss(weight):
        z = train @ weight
        err = (expit(z) - y) / len(y)
        return (np.logaddexp(0, z).mean() - np.mean(z*y) + 0.5*penalty*weight @ weight,
                train.T @ err + penalty*weight)

    fit = minimize(loss, np.zeros(train.shape[1]), method="L-BFGS-B", jac=True)
    if not fit.success:
        raise ValueError("Pair logistic probe did not converge")
    return fit.x


def predict_positions(pairs):
    fit, held = (part["anchored"] for part in pairs)
    if len(fit) < 75 or len(held) < 75:
        return {"measurable": False, "fit_pairs": len(fit), "held_pairs": len(held)}
    base = [np.column_stack((np.ones(len(part)), part[:, 8:])) for part in (fit, held)]
    history = [
        np.column_stack((
            np.log1p(part[:, 4]), np.log1p(part[:, 5] - part[:, 4]),
            (part[:, 5] - part[:, 4]) / np.maximum(part[:, 7], 1),
        ))
        for part in (fit, held)
    ]
    base_scale = np.std(base[0], axis=0).clip(.05)
    base_scale[0] = 1
    scale = np.std(history[0], axis=0).clip(.05)
    rng = np.random.default_rng(SEED)
    # Exchange the position profile inside category and length bands on the training slice.
    keys = 4 * fit[:, 2].astype(np.int32) + np.digitize(fit[:, 6], [35, 70, 120])
    shuffled_history = history[0].copy()
    for code in np.unique(keys):
        row = np.flatnonzero(keys == code)
        shuffled_history[row] = history[0][rng.permutation(row)]
    entries = [
        ("covariates", base[0]/base_scale, base[1]/base_scale),
        ("real_position", np.column_stack((base[0]/base_scale, history[0]/scale)),
         np.column_stack((base[1]/base_scale, history[1]/scale))),
        ("shuffled_position", np.column_stack((base[0]/base_scale, shuffled_history/scale)),
         np.column_stack((base[1]/base_scale, history[1]/scale))),
    ]
    output = {"measurable": True, "fit_pairs": len(fit), "held_pairs": len(held)}
    held_loss = {}
    for arm, x, future in entries:
        coeff = fit_logistic(x, fit[:, 1])
        score = future @ coeff
        loss = np.logaddexp(0, score) - held[:, 1]*score
        output[arm] = {"logloss": float(loss.mean()), "accuracy": float(np.mean((score > 0) == held[:, 1]))}
        held_loss[arm] = loss
    for control in ("covariates", "shuffled_position"):
        delta = held_loss["real_position"] - held_loss[control]
        output[f"real_minus_{control}"] = {
            "delta_logloss": float(delta.mean()),
            "delta_logloss_ci95": cluster_interval(delta, held[:, 0]),
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Local CRC-verified train inventory")
    parser.add_argument("--embeddings", type=Path, required=True, help="Published train memmap directory")
    parser.add_argument("--output", type=Path, required=True, help="Destination audit JSON file")
    args = parser.parse_args()
    parts = json.loads(args.manifest.read_text())
    if len(parts) != 62 or len({Path(part["path"]).resolve() for part in parts.values()}) != 62:
        raise ValueError("Expected the original 62 distinct archive-verified production shards")
    feeds, pairs = gather(parts, args.embeddings)
    out = {"sample_feeds": feeds, "pairs": summarize(pairs, feeds), "position_fit": predict_positions(pairs)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

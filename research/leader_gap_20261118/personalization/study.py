"""Fixed personalized rescoring on local official competition data."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from experiments.neural_fulltrain_20261117.compare import (
    checked_scores,
    paired_bootstrap,
    per_feed_ndcg,
)

FIT_END = 1790110848
TUNE_END = 1790233728
EPS = 1e-8


def parts(root):
    return sorted((root / "impressions").glob("*.parquet"))


def norm(x):
    x = np.asarray(x, dtype="f")
    return x / np.maximum(EPS, np.linalg.norm(x, axis=-1, keepdims=True))


def mem(root):
    path = root if (root / "data.meta").exists() else root / "item_embeddings"
    meta = json.loads((path / "data.meta").read_text())
    return np.memmap(
        path / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"])
    )


def meta(root):
    return pl.read_parquet(
        parts(root), columns=["user_id", "feed_id", "timestamp"]
    ).sort("feed_id")


def vectors(idx, mm):
    idx = np.asarray(idx, dtype=int)
    valid = idx >= 0
    x = np.zeros((len(idx), mm.shape[1]), dtype="f")
    x[valid] = norm(mm[idx[valid]])
    return x, np.any(x != 0, axis=1)


def refs(root, randomized):
    columns = [
        "timestamp",
        "feed_id",
        "user_id",
        "user_embedding",
        "item_id__embedding_idx",
        "target",
    ]
    if not randomized:
        columns += ["pos"]
    mm = mem(root)
    u, ids, times, taste = [], [], [], []
    raw = 0
    for p in parts(root):
        df = pl.read_parquet(p, columns=columns)
        if randomized:
            df = df.filter(pl.col("timestamp") <= FIT_END)
        raw += len(df)
        for row in df.iter_rows(named=True):
            idx = np.asarray(row["item_id__embedding_idx"], dtype=int)
            labels = np.asarray(row["target"])
            yes = np.flatnonzero((labels == 1) & (idx >= 0))
            no = np.flatnonzero((labels == 0) & (idx >= 0))
            user = row["user_embedding"]
            if not len(yes) or not len(no) or user is None or not any(user):
                continue
            if not randomized:
                pos = np.asarray(row["pos"])
                no = np.concatenate(
                    [
                        no[np.lexsort((pos[no], np.abs(pos[no] - pos[i])))[:2]]
                        for i in yes
                    ]
                )
            x, xp = vectors(idx[yes], mm)
            y, yp = vectors(idx[no], mm)
            if not xp.any() or not yp.any():
                continue
            v = x[xp].mean(0) - y[yp].mean(0)
            if np.linalg.norm(v) <= EPS:
                continue
            u.append(user)
            ids.append(row["user_id"])
            times.append(row["timestamp"])
            taste.append(v)
    print(f"bank {root.name} {len(u)}/{raw}", flush=True)
    return norm(np.asarray(u)), np.array(ids), norm(np.asarray(taste)), max(times), raw


def transfer(queries, ids, bank):
    lookup, source_ids, tastes, _, _ = bank
    result = np.zeros_like(queries)
    closest = np.zeros(len(queries))
    for i in range(0, len(ids), 96):
        user = ids[i : i + 96, None]
        sim = queries[i : i + 96] @ lookup.T
        sim[(user > 0) & (user == source_ids)] = -2.0
        idx = np.argpartition(sim, -32, axis=1)[:, -32:]
        result[i : i + 96] = norm(tastes[idx].mean(1))
        closest[i : i + 96] = np.max(sim, axis=1)
    result[~queries.any(1)] = 0
    return result, closest


def correction(base, signal, valid):
    if valid.sum() < 2:
        return base
    q = np.zeros(len(base))
    q[valid] = (rankdata(signal[valid]) - (valid.sum() + 1) / 2) / valid.sum()
    order = np.lexsort((base, base + 0.05 * len(base) * q))
    return np.argsort(order).astype("f") + 1


def sign_p(delta, user):
    inv = np.unique(user, return_inverse=True)[1]
    sums = np.bincount(inv, weights=delta)
    rng = np.random.default_rng(20261118)
    count = 0
    for i in range(100):
        flips = rng.integers(0, 2, (200, len(sums)), dtype="i1")
        count += int(np.sum((2 * flips - 1) @ sums >= sums.sum() - 1e-15))
    return (count + 1) / 20001


def coverage(split, source):
    ids = split["user_id"].to_numpy()
    known = ids > 0
    hit = known & np.isin(ids, source[source > 0])
    return dict(
        feeds=len(ids),
        anonymous=int((~known).sum()),
        known_repeat_feeds=int(hit.sum()),
        all_feed_share=float(hit.mean()),
        known_only_share=float(hit.sum() / known.sum()),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train", type=Path, default=Path("/tmp/avito-ml-cup-2026/neural-raw/train")
    )
    parser.add_argument(
        "--val", type=Path, default=Path("/tmp/avito-model-plan/real_val")
    )
    parser.add_argument(
        "--test", type=Path, default=Path("/tmp/avito-ml-cup-2026/neural-raw/test")
    )
    parser.add_argument(
        "--prepared",
        type=Path,
        default=Path("/tmp/avito-ml-cup-2026/prep-r01-output/features/train"),
    )
    args = parser.parse_args()
    base = checked_scores(
        ROOT / "solution/history-neural-fulltrain-r02/ensemble-validation.parquet",
        labels=True,
    )
    tr, va, te = [meta(p) for p in (args.train, args.val, args.test)]
    assert (
        tr["timestamp"].max() < va["timestamp"].min()
        and va["timestamp"].max() < te["timestamp"].min()
    )
    fit = va.filter(pl.col("timestamp") <= FIT_END)
    splits = dict(
        val_fit=fit,
        val_tune=va.filter(pl.col("timestamp").is_between(FIT_END + 1, TUNE_END)),
        val_late=va.filter(pl.col("timestamp") > TUNE_END),
        test=te,
    )
    prep = (
        pl.scan_parquet(sorted(args.prepared.glob("*.parquet")))
        .select("user_id", "timestamp", "feed_id")
        .unique()
        .collect(engine="streaming")
    )
    assert prep["timestamp"].max() < va["timestamp"].min()
    sources = {"train16": tr, "train64": prep, "val_fit": fit}
    coverage_results = {
        k: {
            n: coverage(s, v["user_id"].to_numpy())
            for n, v in sources.items()
            if k != "val_fit" or n != "val_fit"
        }
        for k, s in splits.items()
    }
    stats = dict(
        coverage=coverage_results,
        bounds={
            n: [len(v), v["timestamp"].min(), v["timestamp"].max()]
            for n, v in (sources | splits).items()
        },
    )
    print(stats, flush=True)
    bank1, bank2 = refs(args.train, False), refs(args.val, True)
    cols = [
        "feed_id",
        "user_id",
        "timestamp",
        "user_embedding",
        "item_id",
        "item_id__embedding_idx",
        "history__item_id",
        "history__item_id__embedding_idx",
    ]
    val = (
        pl.read_parquet(parts(args.val), columns=cols)
        .filter(pl.col("timestamp") > FIT_END)
        .sort("feed_id")
    )
    q = norm(np.asarray(val["user_embedding"].to_list()))
    u = val["user_id"].to_numpy()
    assert max(bank1[3], bank2[3]) < val["timestamp"].min()
    rng = np.random.default_rng(20261118)
    perm = rng.permutation(len(val))
    names = [
        "production32",
        "randomized32",
        "own_history_top4",
        "production32_shuffled",
        "randomized32_shuffled",
    ]
    profiles = []
    stats["banks"] = {}
    for bank, name in zip((bank1, bank2), names):
        pf, nearest = transfer(q, u, bank)
        profiles.append(pf)
        stats["banks"][name] = {
            "eligible": len(bank[1]),
            "total": bank[4],
            "max_time": bank[3],
            "max_cosine_q10_q50_q90": np.quantile(
                nearest[q.any(1)], [0.1, 0.5, 0.9]
            ).tolist(),
        }
    mm = mem(args.val)
    sizes = val["item_id"].list.len().to_numpy()
    feed, item, score, target = (
        base[k].to_numpy() for k in ["feed_id", "item_id", "score", "target"]
    )
    starts = np.r_[0, sizes.cumsum()]
    corrected = np.empty((len(names), len(base)), dtype="f")
    valid_counts = np.zeros((len(val), 3), int)
    for i, row in enumerate(val.iter_rows(named=True)):
        sl = slice(starts[i], starts[i + 1])
        items = np.asarray(row["item_id"])
        order = np.argsort(items)
        assert row["feed_id"] == feed[sl][0] and np.array_equal(items[order], item[sl])
        x, xok = vectors(np.asarray(row["item_id__embedding_idx"])[order], mm)
        hi = np.asarray(row["history__item_id__embedding_idx"])
        hist_ids = np.asarray(row["history__item_id"])
        known = (hi >= 0) & (hist_ids > 0)
        _, unique = np.unique(hist_ids[known], return_index=True)
        hi = np.unique(np.r_[hi[known][unique], hi[(hi >= 0) & (hist_ids <= 0)]])
        h, hok = vectors(hi, mm)
        sim = x @ h[hok].T
        k = min(4, sim.shape[1])
        hsignal = (
            np.partition(sim, -k, axis=1)[:, -k:].mean(1) if k else np.zeros(len(items))
        )
        z = [
            profiles[0][i],
            profiles[1][i],
            None,
            profiles[0][perm[i]],
            profiles[1][perm[i]],
        ]
        for j, pf in enumerate(z):
            if pf is None:
                signal, ok = hsignal, xok & (k > 0)
            else:
                signal, ok = x @ pf, xok & pf.any() & q[i].any()
            corrected[j, sl] = correction(score[sl], signal, ok)
            if j < 3:
                valid_counts[i, j] = ok.sum()
    gids, baseline = per_feed_ndcg(feed, target, score)
    assert np.array_equal(gids, val["feed_id"].to_numpy())
    out = {n: per_feed_ndcg(feed, target, x)[1] for n, x in zip(names, corrected)}
    clusters = np.where(u > 0, u, -gids.astype("int64") - 1)
    stats["results"] = {}
    for mask, split in [
        (val["timestamp"].to_numpy() <= TUNE_END, "tune"),
        (val["timestamp"].to_numpy() > TUNE_END, "late"),
    ]:
        assert (
            abs(
                baseline[mask].mean()
                - {"tune": 0.3786964730277443, "late": 0.37923958770993094}[split]
            )
            < 1e-10
        )
        rec = {
            "base": float(baseline[mask].mean()),
            "usable_feeds": dict(
                zip(names[:3], map(int, (valid_counts[mask] >= 2).sum(axis=0)))
            ),
            "zero_user_vectors": int((~q[mask].any(1)).sum()),
            "unknown_users": int((u[mask] == 0).sum()),
        }
        for n, y in out.items():
            d = (y - baseline)[mask]
            entry = paired_bootstrap(d, clusters[mask])
            entry["ndcg"] = float(y[mask].mean())
            if n in names[:3]:
                entry["p_one_sided_gain"] = sign_p(d, clusters[mask])
                entry["descriptive_user_groups"] = {}
                for group, flag in (("known", u > 0), ("anonymous", u == 0)):
                    segment = mask & flag
                    entry["descriptive_user_groups"][group] = {
                        "feeds": int(segment.sum()),
                        "eligible_feeds": int((valid_counts[segment, names.index(n)] >= 2).sum()),
                        "delta": float((y - baseline)[segment].mean()),
                    }
            rec[n] = entry
        order = sorted(names[:3], key=lambda n: rec[n]["p_one_sided_gain"])
        running = 0
        for j, n in enumerate(order):
            running = max(running, min(1, (3 - j) * rec[n]["p_one_sided_gain"]))
            rec[n]["holm_p_three"] = running
        stats["results"][split] = rec
    (HERE / "results.json").write_text(json.dumps(stats, indent=2) + "\n")
    print("completed", flush=True)


if __name__ == "__main__":
    main()

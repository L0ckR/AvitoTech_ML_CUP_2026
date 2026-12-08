"""Replay the fixed local error analysis with raw competition validation and saved logits."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/neural_fulltrain_20261117"))
from compare import paired_bootstrap  # noqa: E402

KEYS = ["feed_id", "item_id"]
NAMES = ["first8_max", "deep_top3", "recent_category"]
HISTORY = "history__item_id__embedding_idx"
FIT_END = 1790110848
TUNE_END = 1790233728
RAW_COLUMNS = ["feed_id", "timestamp", "user_id", "item_id", "target", "category_id",
               "item_id__embedding_idx", HISTORY, "history__category_id"]
ENRICHED = ["embedding_cosine", "history_cosine_max"]


def tied_bins(values, count, valid):
    """Mid-rank empirical CDF on valid candidates, invariant to candidate order."""
    out = np.zeros(len(values), dtype=int)
    if valid.any():
        v = values[valid]
        ordered = np.sort(v)
        mid = (np.searchsorted(ordered, v) + np.searchsorted(ordered, v, side="right")) / (2 * len(v))
        out[valid] = np.minimum(np.floor(count * mid).astype(int), count - 1)
    return out


def vectors(indices, embeddings):
    vectors = embeddings[np.maximum(indices, 0)].astype(np.float32)
    norm = np.linalg.norm(vectors, axis=1)
    valid = (indices >= 0) & (norm > 0)
    return vectors / np.where(valid, norm, 1)[:, None], valid


def proxies(row, numeric, embeddings):
    category = np.asarray(row["category_id"], dtype=int)
    idx = np.asarray(row["item_id__embedding_idx"], dtype=int)
    hist_idx = np.asarray(row[HISTORY], dtype=int)
    history = np.asarray(row["history__category_id"], dtype=int)
    items, present = vectors(idx, embeddings)
    user_bin = tied_bins(numeric[:, 0], 3, present)
    recent_bin = tied_bins(numeric[:, 1], 3, present)
    strata = (category * 3 + user_bin) * 3 + recent_bin
    outputs = []
    for indices, topk in [(hist_idx[:8], 1), (hist_idx[32:256], 3)]:
        hist, valid = vectors(indices, embeddings)
        eligible = present & (valid.sum() >= topk)
        score = np.zeros(len(category))
        if eligible.any():
            similarity = items @ hist[valid].T
            score = np.partition(similarity, -topk, axis=1)[:, -topk:].mean(axis=1)
        outputs.append((strata, tied_bins(score, 5, eligible), eligible))
    hist_counts = np.bincount(history, minlength=128)
    short_counts = np.bincount(history[:8], minlength=128)
    full_share = hist_counts[category] / max(1, len(history))
    recent_share = short_counts[category] / max(1, min(len(history), 8))
    candidate_count = np.bincount(category, minlength=128)[category]
    stratum = (category * 5 + np.digitize(candidate_count, [2, 5, 15, 40])) * 5
    stratum += np.digitize(full_share, [.001, .05, .2, .6])
    change = np.digitize(recent_share - full_share, [-.15, -.02, .02, .15])
    outputs.append((stratum, change, np.full(len(category), len(history) >= 8)))
    return outputs


class Counts:
    def __init__(self):
        self.n = np.zeros((3200, 5), dtype=np.int64)
        self.y = self.n.copy()

    def add(self, proxy, labels):
        group, bucket, eligible = proxy
        ix = group[eligible], bucket[eligible]
        np.add.at(self.n, ix, 1)
        np.add.at(self.y, ix, labels[eligible])

    def correction(self, proxy):
        group, bucket, eligible = proxy
        scores = np.zeros(len(group))
        if eligible.any():
            ix = group[eligible], bucket[eligible]
            rate = (self.y[group[eligible]].sum(axis=1) + .5) / (self.n[group[eligible]].sum(axis=1) + 1)
            p = (self.y[ix] + 200 * rate) / (self.n[ix] + 200)
            scores[eligible] = .5 * (np.log(p / (1 - p)) - np.log(rate / (1 - rate)))
        return scores


def frames(args):
    raw_shards = sorted((args.raw / "impressions").glob("*.parquet"))
    if not raw_shards:
        raise ValueError("Missing official validation")
    for file in raw_shards:
        raw = pl.read_parquet(file, columns=RAW_COLUMNS)
        num = pl.read_parquet(args.features / file.name, columns=KEYS + ENRICHED)
        num = num.sort(KEYS)
        raw = raw.sort("feed_id")
        sizes = raw["item_id"].list.len().to_numpy()
        offsets = np.r_[0, sizes.cumsum()]
        fids, item = (num[k].to_numpy() for k in KEYS)
        features = num.select(ENRICHED).to_numpy()
        assert len(num) == offsets[-1]
        for i, row in enumerate(raw.iter_rows(named=True)):
            start, end = offsets[i:i + 2]
            order = np.argsort(row["item_id"])
            assert np.all(fids[start:end] == row["feed_id"])
            assert np.array_equal(item[start:end], np.asarray(row["item_id"])[order])
            numeric = features[start:end][np.argsort(order)]
            yield row, numeric, order


def oracle_orders(base, cats, y):
    positive_cat = np.isin(cats, np.unique(cats[y > 0]))
    category_first = np.r_[base[positive_cat[base]], base[~positive_cat[base]]]
    within = base.copy()
    for cat in np.unique(cats[y > 0]):
        positions = np.flatnonzero(cats[base] == cat)
        members = base[positions]
        within[positions] = np.r_[members[y[members] > 0], members[y[members] == 0]]
    return category_first, within


def sign_p(delta, users):
    group = np.unique(users, return_inverse=True)[1]
    totals = np.bincount(group, weights=delta)
    rng = np.random.default_rng(1841)
    observed = totals.sum()
    trials = 4999
    at_least = 0
    for start in range(0, trials, 50):
        signs = rng.integers(0, 2, (min(50, trials - start), len(totals)), dtype=np.int8) * 2 - 1
        at_least += np.sum(signs @ totals >= observed - 1e-12)
    return (1 + at_least) / (1 + trials)


def analyze(args):
    meta = json.loads((args.raw / "data.meta").read_text())
    embeddings = np.memmap(args.raw / "data.memmap", dtype=meta["dtype"], shape=tuple(meta["shape"]), mode="r")
    scores = pl.read_parquet(args.ensemble).sort(KEYS)
    logs = []
    for seed in [42, 666, 2026]:
        data = pl.read_parquet(args.checkpoints / f"seed-{seed}/validation_predictions.parquet").sort(KEYS)
        assert data.select(KEYS + ["target", "tuning"]).equals(scores.select(KEYS + ["target", "tuning"]))
        logs.append(data["score"].to_numpy())
    mean_logits = np.mean(logs, axis=0, dtype=np.float64)
    fids = scores["feed_id"].to_numpy()
    unique, starts, counts = np.unique(fids, return_index=True, return_counts=True)
    intervals = {key: slice(st, st + n) for key, st, n in zip(unique, starts, counts)}
    labels, ids, rank, tuning = (scores[k].to_numpy() for k in ["target", "item_id", "score", "tuning"])
    tables = [Counts() for name in NAMES]
    fit = 0
    for row, numeric, _ in frames(args):
        if row["timestamp"] > FIT_END:
            continue
        assert row["feed_id"] not in intervals
        fit += 1
        for t, proxy in zip(tables, proxies(row, numeric, embeddings)):
            t.add(proxy, np.asarray(row["target"]))
    assert fit == 7543
    records = []
    for row, numeric, order in frames(args):
        if row["timestamp"] <= FIT_END:
            continue
        fid = row["feed_id"]
        sl = intervals[fid]
        assert np.array_equal(np.asarray(row["target"])[order], labels[sl])
        assert np.array_equal(np.asarray(row["item_id"])[order], ids[sl])
        assert np.all(tuning[sl] == (row["timestamp"] <= TUNE_END))
        y, category, items = (np.asarray(row[k]) for k in ["target", "category_id", "item_id"])
        base = order[np.argsort(-rank[sl], kind="stable")]
        anchor = np.zeros(len(y))
        sorted_logits = np.sort(mean_logits[sl])[::-1]
        if np.any(np.diff(sorted_logits) == 0):
            for pos in range(1, len(sorted_logits)):
                if sorted_logits[pos] >= sorted_logits[pos - 1]:
                    sorted_logits[pos] = np.nextafter(sorted_logits[pos - 1], -np.inf)
        anchor[base] = sorted_logits
        assert np.all(np.diff(anchor[base]) < 0)
        discounts = 1 / np.log2(np.arange(len(y)) + 2)
        ideal = discounts[:int(y.sum())].sum()
        def ndcg(ix):
            return np.dot(y[ix], discounts) / ideal if ideal else 1.
        baseline = ndcg(base)
        pos_cats = np.unique(category[y > 0])
        rec = dict(feed_id=fid, user=row["user_id"] or -1 - fid, early=bool(tuning[sl.start]),
                   baseline=baseline, candidates=len(items), positives=int(y.sum()),
                   total_categories=len(np.unique(category)), top1_hit=bool(y[base[0]]),
                   top1_cat_hit=bool(category[base[0]] in pos_cats),
                   top10_has_positive=bool(y[base[:10]].sum()))
        for name, table, proxy in zip(NAMES, tables, proxies(row, numeric, embeddings)):
            shift = table.correction(proxy)
            ix = np.lexsort((items, -(anchor + shift)))
            rec[name] = ndcg(ix) - baseline
            rec[name + "_covered"] = float(proxy[2].mean())
            rec[name + "_changed"] = not np.array_equal(ix, base)
        for name, ix in zip(["category_oracle", "within_category_oracle"], oracle_orders(base, category, y)):
            rec[name] = ndcg(ix) - baseline
        records.append(rec)
    data = pl.DataFrame(records).sort("feed_id")
    assert data["feed_id"].n_unique() == data.height == 6880
    results = {"fit_feeds": fit, "rows": scores.height, "splits": {}}
    for name, early in [("tuning", True), ("late", False)]:
        split = data.filter(pl.col("early") == early)
        users = split["user"].to_numpy()
        out = {"feeds": split.height, "users": len(np.unique(users)), "baseline": split["baseline"].mean(),
               "top1_hit_share": split["top1_hit"].mean(), "top1_correct_category_share": split["top1_cat_hit"].mean(),
               "top10_contains_hit_share": split["top10_has_positive"].mean(), "recipes": {}, "oracles": {}}
        for proxy in NAMES + ["category_oracle", "within_category_oracle"]:
            delta = split[proxy].to_numpy()
            stats = paired_bootstrap(delta, users)
            if proxy in NAMES:
                stats.update(p_one_sided=sign_p(delta, users), mean_feed_candidate_coverage=split[proxy + "_covered"].mean(),
                             feed_with_changed_order_fraction=split[proxy + "_changed"].mean(),
                             ndcg=stats["delta_ndcg"] + out["baseline"])
                out["recipes"][proxy] = stats
            else:
                stats["share_with_improvement"] = stats["improved_feeds"] / split.height
                out["oracles"][proxy] = stats
        for mask, name_ in [(pl.col("top1_hit"), "top1_positive"),
                            (~pl.col("top1_hit") & pl.col("top1_cat_hit"), "top1_negative_correct_category"),
                            (~pl.col("top1_cat_hit"), "top1_other_category")]:
            part = split.filter(mask)
            out.setdefault("segments", {})[name_] = {"feeds": part.height, "share": part.height / split.height,
                "baseline": part["baseline"].mean(), "contribution_to_perfect_ranking_gap":
                (1 - part["baseline"].mean()) * part.height / split.height}
        results["splits"][name] = out
    worst = {n: max(v["recipes"][n]["p_one_sided"] for v in results["splits"].values()) for n in NAMES}
    sorted_names = sorted(worst, key=worst.get)
    holm = np.minimum(1., np.maximum.accumulate([worst[n] * (len(NAMES) - i) for i, n in enumerate(sorted_names)]))
    results["replication_holm_p"] = dict(zip(sorted_names, holm))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("/tmp/avito-model-plan/real_val"))
    p.add_argument("--features", type=Path, default=Path("/tmp/avito-ml-cup-2026/prep-r01-output/features/val"))
    p.add_argument("--ensemble", type=Path, default=ROOT / "solution/history-neural-fulltrain-r02/ensemble-validation.parquet")
    p.add_argument("--checkpoints", type=Path, default=Path("/tmp/avito-fulltrain/results/train-r02"))
    p.add_argument("--out", type=Path, default=Path(__file__).with_name("results.json"))
    args = p.parse_args()
    args.out.write_text(json.dumps(analyze(args), indent=2) + "\n")

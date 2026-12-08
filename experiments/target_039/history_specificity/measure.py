"""Calibrate own-history similarity against a category-matched production history bank."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.target_039.conditional_item_utility.measure import CUT, starts
from experiments.target_039.retrieval.measure import (
    FIT_END, R02, TRAIN, TUNE_END, VAL, fit_logit, item_vectors, load_scores,
    load_vectors, ordinal, paired_statistics, per_feed_ndcg, unit,
)

KEYS = ("feed_id", "item_id")
CAND = ("item_id", "item_id__embedding_idx", "category_id", "target")
HIST = ("history__item_id", "history__item_id__embedding_idx", "history__category_id")
HISTORY = 64
MIN_BANK, MAX_BANK = 48, 768
LEVELS = np.array([.005, .1, .25, .5, .75, .9, .95, .975, .99, .997, .999], np.float32)
SEED = 6619


def donor_bank(paths, query_users, earliest):
    raw = []
    for path in paths:
        p = (pl.scan_parquet(path).filter((pl.col("timestamp") < CUT) & (pl.col("user_id") > 0))
             .select("user_id", "feed_id", "timestamp", *(pl.col(k).list.head(24) for k in HIST))
             .filter(~pl.col("user_id").is_in(query_users.implode()))
             .sort(pl.col("feed_id").hash(seed=SEED), "feed_id").head(768).collect())
        raw.append(p)
    frame = pl.concat(raw)
    if frame["timestamp"].max() >= earliest:
        raise ValueError("Production bank must precede validation")
    last = int(frame["timestamp"].max())
    sizes = frame.height
    rows = (frame.sort(["timestamp", "feed_id"]).unique("user_id", keep="first")
            .explode(HIST).filter((pl.col(HIST[0]) > 0) & (pl.col(HIST[1]) >= 0))
            .with_columns(pl.struct("user_id", HIST[0]).hash(seed=SEED).alias("random_key"))
            .sort(["random_key", "user_id", HIST[0]])
            .unique(["user_id", HIST[2]], keep="first", maintain_order=True)
            .unique([HIST[0], HIST[2]], keep="first", maintain_order=True))
    vectors = load_vectors(TRAIN)
    bank = {}
    for cat, part in rows.group_by(HIST[2], maintain_order=True):
        take = part.head(MAX_BANK)
        ids = take[HIST[0]].to_numpy()
        v = item_vectors(take[HIST[1]].to_numpy(), ids, vectors)
        valid = v.any(axis=1)
        if valid.sum() >= MIN_BANK:
            bank[cat[0]] = (ids[valid], v[valid])
    return bank, {"sampled_feeds": sizes, "latest": last,
                  "banks_by_category": {str(c): len(ids) for c, (ids, _) in bank.items()}}


def local_features(feeds):
    vectors = load_vectors(VAL)
    n = int(feeds["item_id"].list.len().sum())
    data = np.zeros((n, 7), np.float32)
    cursor = 0
    rows = feeds.select(*CAND[:-1], *HIST, "user_embedding")
    for ids, ix, category, hi, hx, hc, profile in rows.iter_rows():
        ids, ix, category, hi, hx, hc = map(np.asarray, [ids, ix, category, hi, hx, hc])
        c = item_vectors(ix, ids, vectors)
        dedup = np.flatnonzero((hi > 0) & (hx >= 0))
        _, unique = np.unique(hi[dedup], return_index=True)
        event = dedup[np.sort(unique)]
        h = item_vectors(hx[event], hi[event], vectors)
        valid = h.any(axis=1)
        h, age, h_cat = h[valid], event[valid], hc[event[valid]]
        candidate_valid = c.any(axis=1)
        dest = data[cursor:cursor + len(ids)]
        dest[:, 0] = candidate_valid
        dest[:, 1] = c @ unit(np.asarray(profile, dtype=np.float32))
        if len(h):
            matrix = h @ c.T
            dest[:, 2] = matrix.max(0)
            for code in np.intersect1d(h_cat, category):
                history = np.flatnonzero(h_cat == code)
                item = np.flatnonzero((category == code) & candidate_valid)
                pair = matrix[np.ix_(history, item)]
                weight = np.exp2(-age[history] / 12)
                dest[item, 3] = len(history)
                dest[item, 4] = pair.max(0)
                dest[item, 5] = np.average(pair, weights=weight, axis=0)
                dest[item, 6] = np.log1p(age[history[pair.argmax(0)]])
        cursor += len(ids)
    raw = (feeds.select("feed_id", "user_id", "timestamp", *CAND).explode(CAND)
           .with_columns([pl.Series("local" + str(i), data[:, i]) for i in range(data.shape[1])]))
    return raw.sort(KEYS)


def background_quantiles(frame, bank):
    vectors = load_vectors(VAL)
    item, index, cat, candidate_ok, counts = (frame[x].to_numpy() for x in
        ("item_id", CAND[1], "category_id", "local0", "local3"))
    q = np.zeros((len(item), len(LEVELS)), np.float32)
    exists = np.zeros(len(frame), bool)
    overlaps = 0
    for code, (donor_ids, donor_vec) in bank.items():
        rows = np.flatnonzero((cat == code) & (candidate_ok > 0) & (counts > 0))
        exists[rows] = True
        for i in range(0, len(rows), 2048):
            sub = rows[i:i+2048]
            c = item_vectors(index[sub], item[sub], vectors)
            cosine = c @ donor_vec.T
            same_id = item[sub, None] == donor_ids[None, :]
            overlaps += int(np.count_nonzero(same_id))
            cosine[same_id] = -1
            q[sub] = np.quantile(cosine, LEVELS, axis=1).T
    return q, exists, overlaps


def placebo_sources(frame, exists):
    item, cat, time, sz, maximum = (frame[k].to_numpy() for k in
        ("item_id", "category_id", "timestamp", "local3", "local4"))
    bins = np.digitize(sz, [2, 4, 8, 16, 32])
    own_bins = np.digitize(maximum, [.0, .2, .3, .4, .5, .6, .7, .8, .9])
    split = (time > FIT_END).astype(int) + (time > TUNE_END)
    key = ((split * 64 + cat) * 6 + bins) * 10 + own_bins
    ix = np.flatnonzero(exists)
    rng = np.random.default_rng(SEED)
    order = np.lexsort((rng.random(len(ix)), item[ix], key[ix]))
    ix = ix[order]
    cuts = np.r_[0, 1 + np.flatnonzero(np.diff(key[ix])), len(ix)]
    donors = np.full(len(frame), -1, dtype=np.int32)
    for a, b in zip(cuts[:-1], cuts[1:], strict=True):
        group = ix[a:b]
        freq = np.diff(np.r_[0, 1 + np.flatnonzero(np.diff(item[group])), len(group)])
        shift = freq.max()
        if 2 * shift <= b - a:
            donors[group] = np.roll(group, shift)
    take = donors >= 0
    if not np.all((item[donors[take]] != item[take]) & (key[donors[take]] == key[take])):
        raise ValueError("Invalid category or geometry matched placebo")
    return donors


def characterize(own, length, q):
    j = (q < own[:, None]).sum(1).clip(1, len(LEVELS) - 1)
    ix = np.arange(len(own))
    lo, hi = q[ix, j - 1], q[ix, j]
    dist = ((own - lo) / np.maximum(hi - lo, 1e-5)).clip(0, 1)
    percentile = (LEVELS[j - 1] + (LEVELS[j] - LEVELS[j - 1]) * dist).clip(.005, .999)
    surprise = -np.log1p(-percentile ** length)
    step = .5 ** (1 / np.maximum(length, 1))
    high = np.searchsorted(LEVELS, step).clip(1, len(LEVELS) - 1)
    frac = (step - LEVELS[high - 1]) / (LEVELS[high] - LEVELS[high - 1])
    median_maximum = q[ix, high - 1] + frac * (q[ix, high] - q[ix, high - 1])
    return np.column_stack((surprise, own - median_maximum)).astype(np.float32)


def measure(frame, true, placebo, covered):
    feed, item, user, time, y = (frame[k].to_numpy() for k in (*KEYS, "user_id", "timestamp", "target"))
    fit = time <= FIT_END
    old = load_scores(frame.filter(pl.Series(fit)), True)
    hold = pl.read_parquet(R02 / "ensemble-validation.parquet").sort(KEYS)
    if not hold.select(*KEYS, "target").equals(frame.filter(pl.Series(~fit)).select(*KEYS, "target")):
        raise ValueError("r02 hold keys differ")
    q0 = np.column_stack([ordinal(feed[fit], item[fit], x) for x in old.T]).mean(1)
    _, n0 = np.unique(feed[fit], return_counts=True)
    _, s1, n1 = np.unique(feed[~fit], return_counts=True, return_index=True)
    q = np.empty(len(frame), np.float32)
    q[fit] = 4 * q0 / np.repeat(n0, n0)
    q[~fit] = 4 * hold["score"].to_numpy() / np.repeat(n1, n1)
    ordinary = frame.select([f"local{i}" for i in range(1, 7)]).to_numpy()
    ordinary[:, 2] = np.log1p(ordinary[:, 2])
    base = np.column_stack((q, covered, ordinary))
    baseline = hold["score"].to_numpy()
    ranks = {"r02": baseline}
    coefficients = {}
    for kind, x in (("cosine", base), ("specificity", np.column_stack((base, true))),
                    ("placebo", np.column_stack((base, placebo)))):
        x = x.astype(np.float32) / x[fit].std(0).clip(.025)
        weights = fit_logit(x[fit], starts(n0), n0, y[fit])
        coefficients[kind] = weights.tolist()
        ranks[kind] = ordinal(feed[~fit], item[~fit], x[~fit] @ weights)
    scores = {k: per_feed_ndcg(feed[~fit], y[~fit], x)[1] for k, x in ranks.items()}
    clusters = np.where(user[~fit][s1] > 0, user[~fit][s1], -feed[~fit][s1].astype(np.int64) - 1)
    groups = time[~fit][s1] <= TUNE_END
    result = {}
    for split, mask in (("early", groups), ("late", ~groups)):
        take = np.repeat(mask, n1) & covered[~fit]
        short = mask & (n1 <= 50)
        comparisons = {}
        for name in ("cosine", "placebo", "r02"):
            delta = scores["specificity"] - scores[name]
            comparisons[name] = {
                "all": paired_statistics(delta[mask], clusters[mask]),
                "short_delta": float(delta[short].mean()),
                "oracle": float(np.maximum(delta, 0)[mask].mean()),
            }
        result[split] = {"feeds": int(mask.sum()), "rows": int(n1[mask].sum()),
                         "short_feeds": int(short.sum()), "covered": int(take.sum()),
                         "positive_covered": int(y[~fit][take].sum()), "pairs": comparisons,
                         "ndcg": {k: float(v[mask].mean()) for k, v in scores.items()}}
    return result, coefficients


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Destination JSON file")
    args = parser.parse_args()
    training = sorted((TRAIN / "impressions").glob("*.parquet"))
    validation = sorted((VAL / "impressions").glob("*.parquet"))
    if len(training) != 16 or len(validation) != 64:
        raise ValueError("Expected 16 production shards and 64 randomized validation shards")
    feeds = (pl.scan_parquet(validation)
             .select("feed_id", "user_id", "timestamp", *CAND, "user_embedding",
                     *(pl.col(k).list.head(HISTORY) for k in HIST)).sort("feed_id").collect())
    query = feeds["user_id"].filter(feeds["user_id"] > 0).unique()
    bank, protocol = donor_bank(training, query, feeds["timestamp"].min())
    print(json.dumps(protocol), flush=True)
    frame = local_features(feeds)
    q, available, overlaps = background_quantiles(frame, bank)
    donors = placebo_sources(frame, available)
    covered = donors >= 0
    own, n = (frame[k].to_numpy()[covered] for k in ("local4", "local3"))
    real, placebo = (np.zeros((len(frame), 2), np.float32) for _ in range(2))
    real[covered] = characterize(own, n, q[covered])
    placebo[covered] = characterize(own, n, q[donors[covered]])
    result, coefficients = measure(frame, real, placebo, covered)
    data = {"bank": protocol, "same_id_donor_hits_excluded": overlaps,
            "available_before_placebo": int(available.sum()), "matched_coverage": int(covered.sum()),
            "corr_real_placebo": float(np.corrcoef(real[covered, 1], placebo[covered, 1])[0, 1]),
            "coefficients": coefficients, "slices": result}
    data["sources"] = {
        "production_shards": [path.name for path in training],
        "randomized_validation_shards": [path.name for path in validation],
        "production_latest_utc": protocol["latest"],
        "validation_earliest_utc": int(feeds["timestamp"].min()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

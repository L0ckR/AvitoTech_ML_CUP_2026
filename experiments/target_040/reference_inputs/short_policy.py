"""Cross-fit a position proxy and estimate randomized display on short train slates."""
import argparse
import fcntl
from pathlib import Path

import lightgbm as lgb
import numba as nb
import numpy as np
import polars as pl
from avito_ranker.data import flatten
from avito_ranker.features.exploration import _average_rank, _pearson
from scipy.special import expit

from neural_prepare import write_json
from ..full_graph import pool
from . import blocks


NAMES = [*blocks.NAMES[:18], "log_history", "anonymous", "candidate_missing", "same_category_slate",
         "history_category_8", "history_category_32", "history_category_256", "category"]
COLS = [blocks.NAMES.index(k) for k in NAMES[:-1]]
BINS = (10, 20, 35, 50)
ROOT = Path(".cache/target040/reference-inputs/short-policy")


def read(src, part, excluded):
    fr, cr, _ = src.ranges(part)
    users = src.feeds["user_id"].to_numpy()[fr]
    feed_ids = src.feeds["feed_id"].to_numpy()[fr]
    indices = np.flatnonzero((src.n[fr] >= BINS[0]) & (src.n[fr] < BINS[-1]) & ~np.isin(users, excluded))
    owners = np.where(users[indices] > 0, users[indices], -1 - feed_ids[indices].astype("i8"))
    sizes = src.n[fr][indices]
    rows = flatten.rows_of_feeds(src.coff[fr][indices] - cr.start, sizes)
    with np.load(src.cache(int(part)), allow_pickle=False) as z:
        x = z["features"][np.ix_(rows, COLS)]
    x = np.column_stack((x, src.values("cand_category_id", cr)[rows])).astype("f4")
    return indices + fr.start, feed_ids[indices], owners, sizes, x, src.values("cand_pos", cr)[rows]


@nb.njit(cache=True)
def position_rank(sizes, pos):
    y = np.empty(len(pos), np.float32)
    start = 0
    for n in sizes:
        end = start + n
        ranks = _average_rank(pos[start:end].astype(np.float64))
        y[start:end] = (ranks - ranks.min()) / (n - 1)
        start = end
    return y


@nb.njit(cache=True)
def order_z(positions, scores):
    return _pearson(_average_rank(positions), _average_rank(scores)) * np.sqrt(len(positions) - 1.)


@nb.njit(cache=True)
def statistics(sizes, pos, predicted, salt):
    out = np.full((len(sizes), 4), np.nan)
    start = 0
    for j,n in enumerate(sizes):
        end = start + n
        p = pos[start:end].astype(np.float64)
        x = predicted[start:end]
        order = np.argsort(salt[start:end])
        if p.min() >= 0 and len(np.unique(p)) == n:
            out[j,3] = 1. if p.max() + 1 > n else 0.
            out[j,0] = order_z(p, x)
            out[j,1] = order_z(p[order[::2]], x[order[::2]])
            out[j,2] = order_z(p[order[1::2]], x[order[1::2]])
        start = end
    return out


def posterior(z, gap, params):
    prior, mu, sigma, gap_random, gap_ordered = params
    random = np.log(prior) - z**2 / 2 + np.where(gap, np.log(gap_random), np.log1p(-gap_random))
    ordered = (np.log1p(-prior) - np.log(sigma) - ((z-mu)/sigma)**2/2
               + np.where(gap, np.log(gap_ordered), np.log1p(-gap_ordered)))
    return expit(random - ordered)


def calibrate(z, gap):
    if len(z) < 100 or not np.isfinite(z).all():
        raise ValueError("Insufficient order evidence")
    params = np.array([.15, 1., 1., .1, .5])
    for _ in range(300):
        r = posterior(z, gap, params)
        w = 1-r
        mu = max(.1, np.average(z, weights=w))
        new = np.array([np.clip(r.mean(), .01, .95), mu, max(.15, np.sqrt(np.average((z-mu)**2, weights=w))),
                        np.clip((r @ gap + 1)/(r.sum()+2), .01, .99),
                        np.clip((w @ gap + 1)/(w.sum()+2), .01, .99)])
        if np.max(np.abs(new - params)) < 1e-7:
            return new
        params = new
    return params


def proxies(src, plan, banned, args):
    x, y, fold = [], [], []
    for part in plan:
        _, _, owners, sizes, features, pos = read(src, part, banned)
        x.append(features)
        y.append(position_rank(sizes, pos))
        fold.append(np.repeat(owners % 2, sizes))
    matrix, target, halves = np.concatenate(x), np.concatenate(y), np.concatenate(fold)
    result, hashes = [], {}
    for k in range(2):
        use = halves == k
        data = lgb.Dataset(matrix[use], label=target[use], feature_name=NAMES, categorical_feature=["category"])
        model = lgb.train(dict(objective="regression", num_leaves=31, min_data_in_leaf=200, learning_rate=.08,
                               max_bin=63, num_threads=args.threads, deterministic=True, force_col_wise=True,
                               verbosity=-1, seed=7843), data, num_boost_round=100)
        path = args.run / f"position-{k}.txt"
        tmp = path.with_suffix(".partial")
        model.save_model(str(tmp))
        tmp.replace(path)
        result.append(model)
        hashes[str(k)] = pool.digest(path)
    return result, hashes


def run(args):
    src = blocks.Source("train")
    banned = np.unique(np.concatenate([flatten.read_feeds(s)["user_id"].to_numpy() for s in ("val", "test")]))
    banned = banned[banned > 0]
    plan = blocks.order(len(src.n), "train")[:args.blocks]
    models, hashes = proxies(src, plan[:48], banned, args)
    pieces = []
    for part in plan:
        fidx, feeds, owners, sizes, x, pos = read(src, part, banned)
        assigned = np.repeat(owners % 2, sizes)
        predictions = np.empty(len(x))
        for k, model in enumerate(models):
            use = assigned != k
            predictions[use] = model.predict(x[use], num_threads=args.threads)
        rng = np.random.default_rng(971633 + int(part))
        stats = statistics(sizes, pos, predictions, rng.random(len(pos)))
        pieces.append(pl.DataFrame(dict(fidx=fidx, feed_id=feeds, owner=owners, size=sizes,
            block=np.full(len(fidx),part), z=stats[:,0], half_a=stats[:,1], half_b=stats[:,2], gap=stats[:,3])))
    frame = pl.concat(pieces).sort("fidx")
    size, owner, block, z, a, b, gap = [frame[k].to_numpy() for k in ("size","owner","block","z","half_a","half_b","gap")]
    valid = np.isfinite(np.column_stack([z,a,b,gap])).all(axis=1)
    cells = np.digitize(size, BINS[1:-1])
    p = np.zeros(len(frame), "f4")
    audits = {}
    for k in range(len(BINS)-1):
        here = valid & (cells == k)
        fit, held = here & (owner % 7 == 0), here & (owner % 7 == 1)
        full, half = [calibrate(v[fit], gap[fit].astype(bool)) for v in (z,a)]
        p[here] = posterior(z[here], gap[here].astype(bool), full)
        w = posterior(a[held], gap[held].astype(bool), half)
        audits[str(BINS[k])] = dict(feeds=int(here.sum()), fit=int(fit.sum()), held=int(held.sum()),
            parameters=full.tolist(), half_parameters=half.tolist(), average_probability=float(p[here].mean()),
            independent_half_z=float(b[held].mean()), weighted_half_z=float(np.average(b[held],weights=w)),
            effective_held_feeds=float(w.sum()**2/(w @ w)))
    # Preserve the complete set of probabilities in each time block and length bin for the placebo.
    shuffled = p.copy()
    rng = np.random.default_rng(3779)
    for part in plan:
        for k in range(len(BINS)-1):
            ids = np.flatnonzero(valid & (block == part) & (cells == k))
            shuffled[ids] = p[rng.permutation(ids)]
    if frame["fidx"].n_unique() != len(frame) or not np.isfinite(p).all() or not np.array_equal(np.sort(p),np.sort(shuffled)):
        raise ValueError("Incomplete policy roster or mismatched placebo")
    path = args.run / "train.parquet"
    tmp = path.with_suffix(".partial")
    frame.select("fidx","feed_id","size").with_columns(pl.Series("actual",p),pl.Series("shuffled",shuffled)).write_parquet(tmp)
    tmp.replace(path)
    result = dict(blocks=plan.tolist(), proxy_blocks=plan[:48].tolist(), model_sha=hashes, feature_names=NAMES,
        folds="Position predictors are applied exclusively to the opposite buyer half. Anonymous feed IDs are separate groups.",
        mixture="Fixed standard-normal randomized z; ordered Gaussian; separate Bernoulli hole probabilities.",
        bins=list(BINS), total=len(frame), candidates=int(size.sum()), valid=int(valid.sum()), excluded_buyers=len(banned),
        audits=audits, probability_sha=pool.digest(path), code_sha=pool.digest(Path(__file__)))
    write_json(args.run / "receipt.json", result)
    write_json(Path(__file__).with_name(f"short-policy-{args.blocks}.json"), result)
    print(result["total"],result["valid"],audits,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--blocks", type=int, default=256)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--run", type=Path, default=ROOT)
    args = p.parse_args()
    if args.blocks < 64:
        p.error("Use at least 64 distinct source blocks")
    args.run.mkdir(parents=True, exist_ok=True)
    with (args.run / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)

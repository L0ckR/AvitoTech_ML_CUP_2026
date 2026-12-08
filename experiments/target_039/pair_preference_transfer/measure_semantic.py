"""Transfer semantic comparison edges after removing ordinary node utilities."""

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.target_039.new_signal.positive_regimes import (
    FIT_END,
    R02,
    TUNE_END,
    paired_bootstrap,
    per_feed_ndcg,
    score_frame,
)
from experiments.target_039.pair_preference_transfer.measure_exact import edges, oracle_by_feed
from experiments.target_039.retrieval.measure import TRAIN, VAL, item_vectors, load_vectors
from research.semantic_ids_20261118.quantize import assign, fit_book

SEED = 20261119
DIM = 64
NODES = DIM * 54
DAY = 86400
SID = ROOT / "solution/sid-next-item-20261118/per_feed.parquet"
KEYS = ("feed_id", "item_id")


def draws(frame, rng):
    positive, negative, flags = [], [], []
    for ids, index, cat, y, pos in frame.iter_rows():
        ids, index, cat, y, pos = [np.asarray(v, dtype=np.int32) for v in (ids, index, cat, y, pos)]
        valid = (index >= 0) & (ids > 0) & (pos.max() - pos >= 4) & (cat >= 0) & (cat < 54)
        for p in np.flatnonzero(valid & (y == 1)):
            pool = np.flatnonzero(valid & (y == 0) & (ids != ids[p])
                                  & (np.abs(pos - pos[p]) <= 8) & (pos != pos[p]))
            if not len(pool):
                continue
            sample = rng.choice(pool, size=min(len(pool), 4), replace=False)
            positive.extend((ids[p], index[p], cat[p]) for _ in sample)
            negative.extend((ids[n], index[n], cat[n]) for n in sample)
            flags.extend((int(pos[p] - pos[n]), pos.max() >= 30) for n in sample)
    return np.asarray(positive), np.asarray(negative), np.asarray(flags)


def codes(rows, vectors, book):
    a, i, c = rows.T
    features = item_vectors(i, a, vectors)
    return np.where(np.any(features != 0, axis=1), c * DIM + assign(features, book), -1)


def p_pairs(p, n, gap, vectors, book):
    a, b = [codes(v, vectors, book) for v in (p, n)]
    okay = (a >= 0) & (b >= 0) & (a != b)
    a, b, gap = a[okay], b[okay], gap[okay]
    order = a < b
    a, b = np.minimum(a, b), np.maximum(a, b)
    offset = np.where(order, gap[:, 0], -gap[:, 0])
    pos_type = (np.abs(offset) > 4) + 2 * gap[:, 1]
    return a, b, order.astype(np.float64), (offset > 0).astype(np.float64), pos_type, np.sign(offset)


def learn(p):
    a, b, y, _, pos_group, sign = p
    def objective(w):
        z = w[a] - w[b] + w[NODES + pos_group] * sign
        prob = expit(z)
        m = (prob - y) / len(y)
        grad = (
            np.bincount(a, weights=m, minlength=NODES)
            - np.bincount(b, weights=m, minlength=NODES)
        )
        nuisance = np.bincount(pos_group, weights=m * sign, minlength=4)
        ridge = 0.002 * w
        value = np.logaddexp(0., z).mean() - (z * y).mean()
        return value + 0.5 * (w @ ridge), np.r_[grad, nuisance] + ridge
    result = minimize(objective, np.zeros(NODES + 4), jac=True, method="L-BFGS-B",
                      options={"maxiter": 96, "ftol": 1e-11})
    if not np.isfinite(result.fun):
        raise ValueError("Invalid conditional Bradley-Terry fit")
    return result.x


def edge_fit(p, weights, rng):
    a, b, y, after, base, sign = p
    key, bucket = np.unique(a * NODES + b, return_inverse=True)
    z = weights[a] - weights[b] + weights[NODES + base] * sign
    f = expit(z)
    count = np.bincount(bucket)
    after_count = np.bincount(bucket, weights=after)
    support = (count >= 6) & (after_count >= 2) & (count - after_count >= 2)
    score = np.bincount(bucket, weights=y - f) / (np.bincount(bucket, weights=f * (1-f)) + 4)
    key, score, count = key[support], score[support], count[support]
    category_a = (key // NODES) // DIM
    category_b = (key % NODES) // DIM
    strata = np.column_stack((category_a, category_b, np.digitize(count, [9, 17, 33, 65])))
    _, membership = np.unique(strata, return_inverse=True, axis=0)
    order = np.argsort(membership, kind="stable")
    randomized = score.copy()
    supported = np.zeros(len(key), bool)
    for group in np.split(order, np.flatnonzero(np.diff(membership[order])) + 1):
        if len(group) > 1:
            u = rng.permutation(group)
            randomized[u] = score[np.roll(u, 1)]
            supported[u] = True
    return key[supported], score[supported], randomized[supported], count[supported]


def lookup(a, b, weights, values):
    k, v, w, n = values
    valid_codes = (a >= 0) & (b >= 0) & (a != b)
    idx = np.searchsorted(k, np.minimum(a,b) * NODES + np.maximum(a,b)).clip(max=len(k)-1)
    match = valid_codes & (k[idx] == np.minimum(a,b) * NODES + np.maximum(a,b))
    sign = np.where(a < b, 1, -1)
    raw = weights[a.clip(0)] - weights[b.clip(0)]
    actual = np.where(match, v[idx] * sign, 0.)
    shuffled = np.where(match, w[idx] * sign, 0.)
    count = np.where(match, n[idx], 0)
    return raw, actual, shuffled, count


def source():
    paths = sorted((TRAIN / "impressions").glob("*.parquet"))
    if len(paths) != 16:
        raise ValueError("Expected the 16 local production impression shards")
    raw = pl.scan_parquet(paths)
    r_ids = (pl.scan_parquet(VAL / "impressions/*.parquet").select("user_id").unique()
             .filter(pl.col("user_id") > 0).collect()["user_id"])
    sample = raw.filter((pl.col("user_id") > 0) & (~pl.col("user_id").is_in(r_ids.implode())))
    last = sample.select(pl.col("timestamp").max()).collect().item()
    hold = pl.col("user_id").hash(seed=SEED) % 5 == 0
    fields = ("item_id", "item_id__embedding_idx", "category_id", "target", "pos")
    src, valid = [
        sample.filter(mask).sort("feed_id").select("user_id", "timestamp", *fields).collect()
        for mask in (
            (pl.col("timestamp") <= last - 3 * DAY) & ~hold & (pl.col("feed_id") % 2 == 0),
            (pl.col("timestamp") > last - 2 * DAY) & hold,
        )
    ]
    if src["timestamp"].max() >= valid["timestamp"].min():
        raise ValueError("Production held outcomes must be later than production fit")
    if set(src["user_id"]) & set(valid["user_id"]):
        raise ValueError("Production fit and evaluation must not share known users")
    gen = np.random.default_rng(SEED)
    vectors = load_vectors(TRAIN)
    a, b, g = draws(src.select(fields), gen)
    c, d, h = draws(valid.select(fields), gen)
    tmp = np.vstack((a, b))
    sample = tmp[gen.choice(len(tmp), size=20000, replace=False)]
    learn_vectors = item_vectors(sample[:, 1], sample[:, 0], vectors)
    book = fit_book(learn_vectors[np.any(learn_vectors, axis=1)], gen)
    fit, held = p_pairs(a, b, g, vectors, book), p_pairs(c, d, h, vectors, book)
    weights = learn(fit)
    pair_scores = edge_fit(fit, weights, gen)
    if not len(pair_scores[0]):
        raise ValueError("No opposite-order semantic pairs support an empirical edge")
    a, b, y, _, pos, sign = held
    score, real, fake, cnt = lookup(a,b,weights,pair_scores)
    before = score + weights[NODES + pos] * sign
    supported = cnt > 0
    p = {
        "latest_P_timestamp": last, "fit_pairs": len(fit[0]), "held_pairs": len(held[0]),
        "learned_edges": len(pair_scores[0]), "matched_held_pairs": int(supported.sum()),
        "held_production_pair_loss": {
            name: float(np.mean((np.logaddexp(0., z) - y*z)[supported]))
            for name, z in (("node",before),("true",before+real),("shuffled",before+fake))
        },
    }
    return book, weights, pair_scores, p


def r_test(book, weights, pair_scores, p):
    frame, data, pair = edges()
    if p["latest_P_timestamp"] >= frame["timestamp"].min():
        raise ValueError("P labels must precede R")
    rows = (
        pl.scan_parquet(VAL / "impressions/*.parquet")
        .select("feed_id", "item_id", "item_id__embedding_idx", "category_id")
        .explode("item_id", "item_id__embedding_idx", "category_id")
        .join(frame.select(KEYS).lazy(), on=KEYS, how="semi").sort(KEYS).collect()
    )
    if not rows.select(KEYS).equals(frame.select(KEYS)):
        raise ValueError("Candidate vectors and ranking cache differ")
    ref, challenge = [pair[name].to_numpy() for name in ("first_row", "row")]
    selected, inverse = np.unique(np.r_[ref, challenge], return_inverse=True)
    input_rows = rows[selected].select("item_id", "item_id__embedding_idx", "category_id").to_numpy()
    voc = codes(input_rows, load_vectors(VAL), book)
    opponent, contestant = np.split(voc[inverse], 2)
    theta, actual, rewired, n = lookup(contestant, opponent, weights, pair_scores)
    y = data["candidate_labels"]
    difference = y[challenge] - y[ref]
    groups = data["row_group"][challenge]
    time, user = data["times"], data["users"]
    held_users = np.unique(user[(time > FIT_END) & (user > 0)])
    old = (time <= FIT_END) & (~np.isin(user, held_users))
    fitting = old[groups]
    model_input = np.column_stack((
        data["matrix"][ref], data["matrix"][challenge], theta, np.log1p(n), pair["rank"].to_numpy(),
    )).astype(np.float32)
    params = dict(objective="regression", metric="None", num_leaves=15, min_data_in_leaf=128,
                  max_bin=63, lambda_l2=6., learning_rate=.04, seed=SEED, force_col_wise=True,
                  verbosity=-1, deterministic=True, num_threads=3)
    r_score = {}
    feature_usage = {}
    width = np.bincount(groups, minlength=len(time))
    for arm, extra in (("node", None), ("true", actual), ("shuffled", rewired)):
        features = model_input if extra is None else np.column_stack((model_input, extra)).astype(np.float32)
        # Each feed has equal weight independent of shortlist length.
        dataset = lgb.Dataset(
            features[fitting], difference[fitting], weight=1 / width[groups[fitting]]
        )
        fit = lgb.train(params, dataset, num_boost_round=96)
        r_score[arm] = fit.predict(features, num_threads=3)
        if extra is not None:
            feature_usage[arm] = {
                "number_of_tree_splits": int(fit.feature_importance(importance_type="split")[-1]),
                "gain": float(fit.feature_importance(importance_type="gain")[-1]),
            }
    exact_rows = (time > FIT_END)[data["row_group"]]
    aligned = score_frame(R02 / "ensemble-validation.parquet", frame.filter(exact_rows)).to_numpy()
    archived = data["exact_r02"].copy()
    np.testing.assert_array_equal(aligned, archived[exact_rows])
    item, feed, label = frame["item_id"].to_numpy(), frame["feed_id"].to_numpy(), y
    discount = 1 - 1 / np.log2(pair["rank"].to_numpy() + 1)
    ndcg = {"r02": per_feed_ndcg(feed, label, archived)[1]}
    sid = pl.read_parquet(SID).sort("feed_id")
    held = time > FIT_END
    np.testing.assert_array_equal(data["feed_ids"][held], sid["feed_id"].to_numpy())
    np.testing.assert_allclose(ndcg["r02"][held], sid["r02"], atol=1e-12, rtol=0)
    gate = (data["groups"] >= 51) & (data["groups"] <= 119)
    incumbent = ndcg["r02"].copy()
    incumbent[held] = np.where(gate[held], sid["deployment_behavioral"], incumbent[held])
    ndcg["sid"] = incumbent
    effect = {}
    available = np.flatnonzero(n > 0)
    if not len(available):
        raise ValueError("No randomized candidate pair with bilateral production support")
    for k, s in r_score.items():
        margin = s * discount
        order = available[
            np.lexsort((pair["rank"].to_numpy()[available], -margin[available], groups[available]))
        ]
        best = order[np.r_[True,np.diff(groups[order])!=0]]
        best = best[margin[best] > 0]
        swapped = archived.copy()
        left, right = challenge[best], ref[best]
        swapped[left], swapped[right] = archived[right], archived[left]
        metric = per_feed_ndcg(feed, label, swapped)[1]
        ndcg[k] = metric
        ndcg[f"sid_{k}"] = np.where(gate, incumbent, metric)
        effect[k] = groups[best]
    oracle = oracle_by_feed(groups, difference * discount / data["idcg"][groups], n > 0, len(time))
    report = {
        "fit_R_feeds": int(old.sum()),
        "edge_feature_usage": feature_usage,
        "true_feature_std_supported": float(actual[n > 0].std()),
        "waves": {},
    }
    waves = (("early", held & (time <= TUNE_END)), ("late", time > TUNE_END))
    if [int(mask.sum()) for _, mask in waves] != [2069, 4811]:
        raise ValueError("Unexpected randomized evaluation waves")
    for wave, mask in waves:
        use = mask[groups] & (n > 0)
        discordant = use & (difference != 0)
        report["waves"][wave] = {
            "feeds": int(mask.sum()),
            "supported_edges": int(use.sum()),
            "compared_pair_predictions_changed_vs_node": int(
                np.sum(use & (r_score["true"] != r_score["node"]))
            ),
            "discordant_edges": int(discordant.sum()),
            "oracle_supported_swap": float(oracle[mask].mean()),
            "learned_pair_direction_accuracy": {
                key: float(((s[discordant] > 0) == (difference[discordant] > 0)).mean())
                for key, s in r_score.items()
            },
            "ndcg": {k: float(v[mask].mean()) for k, v in ndcg.items()},
            "swapped_feeds": {k: int(mask[g].sum()) for k,g in effect.items()},
            "delta": {
                f"{a}_minus_{b}": paired_bootstrap((ndcg[a]-ndcg[b])[mask],user[mask])
                for a,b in (("true","node"),("true","shuffled"),("true","r02"),
                            ("sid_true","sid_node"),("sid_true","sid"))
            },
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Destination for the semantic-edge results JSON")
    args = parser.parse_args()
    book, theta, p_edges, p = source()
    print("P transfer", p, flush=True)
    r = r_test(book, theta, p_edges, p)
    result = {"production": p, "randomized": r}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

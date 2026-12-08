"""Learn whether a challenger from another ranker's top three should be first."""

import argparse
import json
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.neural_fulltrain_20261117.compare import digest, ordinal, paired_bootstrap, per_feed_ndcg
from experiments.target_039.learner.fit import (
    FIT_END, KEYS, OOF, PREPARED, R02, SCORES, TUNE_END, score_features,
)
from item_priors import add_item_priors

RAW = Path("/tmp/avito-model-plan/real_val/impressions")
SID = ROOT / "solution/sid-next-item-20261118/per_feed.parquet"
NUMERIC = (
    *(f"f{i}" for i in range(1, 6)), *(f"f{i}_feed_rank" for i in range(1, 6)),
    "embedding_cosine", "history_cosine_max", "history_cosine_mean", "embedding_missing",
    "history_category_id_count", "history_category_id_recency", "feed_category_count",
)
FUSION_WEIGHTS = (0.75, 0.125, 0.125)
SEED = 666


def load_scores(threads):
    model_path = ROOT / "solution/catboost.cbm"
    if digest(model_path) != json.loads((OOF / "run.json").read_text())["tree_model_hashes"][model_path.name]:
        raise ValueError("CatBoost differs from the artifact used for the OOF models")
    frame = pl.read_parquet(sorted((PREPARED / "val").glob("*.parquet"))).sort(KEYS)
    structural = (*KEYS, "target", "timestamp", "user_id", "category_id")
    raw = pl.scan_parquet(sorted(RAW.glob("*.parquet"))).select(*structural).explode(
        "item_id", "target", "category_id").sort(KEYS).collect()
    if not frame.select(structural).equals(raw) or frame.select(pl.struct(KEYS).n_unique()).item() != len(frame):
        raise ValueError("Prepared randomized keys, metadata or labels differ from the raw archive")
    with_priors = add_item_priors(frame, pl.read_parquet(ROOT / "solution/item_priors.parquet"))
    return score_features(with_priors, "val", threads)


def proposals(base, tree_ranks, feed, item, starts, widths):
    ordered = [np.lexsort((item, -rank, feed)) for rank in (base, *tree_ranks)]
    owners, incumbent, challenger = [], [], []
    for i, (start, width) in enumerate(zip(starts, widths)):
        first = ordered[0][start]
        top = np.unique(np.concatenate([order[start:start + min(width, 3)] for order in ordered]))
        other = top[top != first]
        owners.extend([i] * len(other))
        incumbent.extend([first] * len(other))
        challenger.extend(other)
    return tuple(np.asarray(x, dtype=np.int64) for x in (owners, incumbent, challenger))


def pair_features(frame, raw, ranks, base, starts, widths, owner, incumbent, challenger):
    choice = frame["category_id"].to_numpy()
    width = np.repeat(widths, widths)
    normalized = np.empty_like(raw)
    for start, count in zip(starts, widths):
        block = raw[start:start + count]
        lower, middle, upper = np.quantile(block, [0.1, 0.5, 0.9], axis=0)
        normalized[start:start + count] = ((block - middle) / np.maximum(upper - lower, 0.001)).clip(-8, 8)
    model_rank = np.log1p(width[:, None] - ranks)
    general = np.column_stack((np.log1p(width[incumbent]), choice[incumbent] == choice[challenger],
                              np.log1p(width[challenger] - base[challenger])))
    numeric = frame.select(NUMERIC).to_numpy().astype(np.float32)
    neural = np.column_stack((model_rank[:, :3], normalized[:, :3], numeric))
    trees = np.column_stack((model_rank[:, 3:], normalized[:, 3:]))
    neutral = np.column_stack((general, neural[incumbent], neural[challenger], neural[challenger] - neural[incumbent]))
    full = np.column_stack((neutral, trees[incumbent], trees[challenger], trees[challenger] - trees[incumbent]))
    if len(neutral) != len(owner):
        raise ValueError("One feature vector per proposed exchange is required")
    return neutral, full


def fit_policies(x, neutral, train, outcome, weights, threads):
    default = {"learning_rate": 0.05, "num_leaves": 12, "min_data_in_leaf": 192,
               "lambda_l2": 10, "verbosity": -1, "force_col_wise": True,
               "deterministic": True, "num_threads": threads, "seed": SEED}

    def build(features, labels, mask, objective, rounds):
        y = labels[mask]
        if objective == "binary" and len(np.unique(y)) != 2:
            raise ValueError("Both outcomes must be present for the binary stage")
        model = lgb.train({**default, "objective": objective},
                          lgb.Dataset(features[mask], label=y, weight=weights[mask]),
                          num_boost_round=rounds)
        return model.predict(features, num_threads=threads)

    direct = build(x, outcome, train, "regression", 64)
    no_tree = build(neutral, outcome, train, "regression", 64)
    different = outcome != 0
    disagreement = build(x, different, train, "binary", 32)
    prefer = build(x, outcome > 0, train & different, "binary", 32)
    return {"direct": direct, "direct_without_tree_scores": no_tree,
            "two_stage": disagreement * (2 * prefer - 1)}


def choose(expected, owner, candidates, count):
    chosen = np.full(count, -1, dtype=np.int64)
    if len(expected) == 0:
        return chosen
    order = np.lexsort((candidates, -expected, owner))
    group = owner[order]
    first = order[np.r_[True, group[1:] != group[:-1]]]
    selected = first[expected[first] > 0]
    chosen[owner[selected]] = selected
    return chosen


def run(threads):
    frame = load_scores(threads)
    feed, item, target = (frame[name].to_numpy() for name in (*KEYS, "target"))
    ids, starts, widths = np.unique(feed, return_index=True, return_counts=True)
    time = frame["timestamp"].to_numpy()[starts]
    user = frame["user_id"].to_numpy()[starts]
    fit = time <= FIT_END
    early = (time > FIT_END) & (time <= TUNE_END)
    late = time > TUNE_END
    if (fit.sum(), early.sum(), late.sum()) != (7543, 2069, 4811):
        raise ValueError("Evaluation split membership changed")
    held = np.repeat(~fit, widths)
    active_fit = fit & ~(np.isin(user, user[~fit]) & (user > 0))
    raw = frame.select(SCORES).to_numpy()
    ranks = np.stack([ordinal(feed, item, scores) for scores in raw.T], axis=1)
    base = ordinal(feed, item, ranks[:, :3].sum(axis=1))
    archive = pl.read_parquet(R02 / "ensemble-validation.parquet").sort(KEYS)
    if not archive.select(*KEYS, "target").equals(frame.filter(held).select(*KEYS, "target")):
        raise ValueError("Held randomized keys or labels differ from the ranking archive")
    np.testing.assert_array_equal(base[held], archive["score"].to_numpy())
    owner, first, alternative = proposals(base, ranks[:, 3:].T, feed, item, starts, widths)
    exposure = np.bincount(owner, minlength=len(ids))
    ndcg = per_feed_ndcg(feed, target, base)[1]
    sid = pl.read_parquet(SID).sort("feed_id")
    np.testing.assert_array_equal(ids[~fit], sid["feed_id"].to_numpy())
    np.testing.assert_allclose(ndcg[~fit], sid["r02"], atol=1e-12, rtol=0)
    sid_active = (widths >= 51) & (widths <= 119) & ~fit
    deployed = ndcg.copy()
    deployed[sid_active] = sid["deployment_behavioral"].to_numpy()[sid_active[~fit]]
    positives = np.add.reduceat(target, starts).astype(np.int64)
    discount = 1 / np.log2(np.arange(widths.max()) + 2)
    ideal = np.r_[0., discount.cumsum()][positives]
    if not (ideal > 0).all():
        raise ValueError("Expected at least one positive per curated randomized feed")
    challenger_position = (widths[owner] - base[alternative]).astype(np.int64)
    impact = discount[0] - discount[challenger_position]
    outcome = target[alternative].astype(np.float32) - target[first]
    actual_gain = outcome * impact / ideal[owner]
    train = active_fit[owner]
    weights = 1 / (ideal[owner] * exposure[owner])
    neutral, x = pair_features(frame, raw, ranks, base, starts, widths, owner, first, alternative)
    policies = fit_policies(x, neutral, train, outcome, weights, threads)
    mixed = np.column_stack((base, ranks[:, 3:])) @ np.asarray(FUSION_WEIGHTS)
    policies["fixed_rank_fusion"] = (mixed[alternative] - mixed[first]) / widths[owner]
    oracle_sources = {"oracle_swap": np.ones(len(owner), dtype=bool),
                      "oracle_r02_top3": challenger_position < 3}
    for name, admissible in oracle_sources.items():
        policies[name] = np.where(admissible, actual_gain / impact, -np.inf)
    forecasts = {k: choose(v * impact, owner, alternative, len(ids)) for k, v in policies.items()}
    groups = np.where(user > 0, user, -1 - ids.astype(np.int64))
    results = {name: {"feeds": int(mask.sum()), "r02": float(ndcg[mask].mean()),
                      "sid": float(deployed[mask].mean()),
                      "all_proposals": int((mask[owner]).sum()),
                      "at_least_one_profitable_proposal": int(np.unique(owner[mask[owner] & (actual_gain > 0)]).size),
                      "policies": {}}
               for name, mask in (("early", early), ("late", late))}
    measures = {}
    for label, proposal in forecasts.items():
        swapped = proposal >= 0
        p = proposal[swapped]
        mutated = base.copy()
        mutated[first[p]], mutated[alternative[p]] = base[alternative[p]], base[first[p]]
        score = per_feed_ndcg(feed, target, mutated)[1]
        predicted_gain = np.zeros(len(ids))
        predicted_gain[swapped] = actual_gain[p]
        np.testing.assert_allclose(score - ndcg, predicted_gain, atol=1e-12, rtol=0)
        if label in oracle_sources:
            optimum = np.zeros(len(ids))
            admissible = oracle_sources[label]
            np.maximum.at(optimum, owner[admissible], actual_gain[admissible])
            np.testing.assert_allclose(score - ndcg, optimum, atol=1e-12, rtol=0)
        retained = np.where(sid_active, deployed, score)
        proposals_from_tree = swapped.copy()
        proposals_from_tree[swapped] = challenger_position[p] >= 3
        measures[label] = (score, retained, swapped, proposals_from_tree)
    for name, mask in (("early", early), ("late", late)):
        for label, (score, retained, swapped, tree_swapped) in measures.items():
            delta = (retained - deployed)[mask]
            results[name]["policies"][label] = {
                "changed_feeds": int((swapped & mask).sum()),
                "changed_outside_r02_top3": int((tree_swapped & mask).sum()),
                "ndcg": float(score[mask].mean()),
                "vs_r02": paired_bootstrap((score - ndcg)[mask], groups[mask]),
                "preserve_sid_vs_sid": paired_bootstrap(delta, groups[mask]),
                "preserve_sid_profitable_proposals_only": float(np.maximum(0, delta).mean()),
            }
        for label, control in (("two_stage", "direct"), ("direct", "direct_without_tree_scores"),
                               ("oracle_swap", "oracle_r02_top3")):
            test, reference = measures[label][1], measures[control][1]
            results[name][f"preserve_sid_{label}_vs_{control}"] = paired_bootstrap(
                (test - reference)[mask], groups[mask])
    return {"fit_feeds": int(active_fit.sum()), "fit_pairs": int(train.sum()),
            "fit_pairs_with_discordant_labels": int((train & (outcome != 0)).sum()),
            "removed_fit_feeds_shared_users": int((fit & ~active_fit).sum()),
            "features": {"candidate_and_neural": neutral.shape[1], "with_tree_scores": x.shape[1]},
            "splits": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.threads), indent=2, allow_nan=False) + "\n")

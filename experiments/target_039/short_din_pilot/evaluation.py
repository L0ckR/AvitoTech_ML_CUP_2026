"""Freeze short-feed exchange proposals and evaluate paired DIN representations against r02."""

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
from experiments.target_039.top_swap_fusion.measure import (
    FIT_END, KEYS, R02, SCORES, TUNE_END, choose, load_scores, pair_features, proposals,
)

SEEDS = (42, 666)
ARMS = ("base", "real_scalar", "real_vector", "shuffled_vector")
HEAD = dict(objective="multiclass", num_class=3, learning_rate=0.05, num_leaves=12,
            min_data_in_leaf=192, lambda_l2=10, verbosity=-1, force_col_wise=True,
            deterministic=True, seed=666, feature_fraction=1.0, bagging_fraction=1.0)
ROUNDS = 64


def prepare(directory, threads):
    directory.mkdir(parents=True, exist_ok=True)
    full = load_scores(threads).sort(KEYS)
    roster = full.group_by("feed_id").agg(pl.first("user_id", "timestamp"), pl.len().alias("width"))
    held_users = roster.filter((pl.col("timestamp") > FIT_END) & (pl.col("user_id") > 0))["user_id"]
    fit = pl.col("timestamp") <= FIT_END
    shared = fit & (pl.col("user_id") > 0) & pl.col("user_id").is_in(held_users.implode())
    if (roster.height, roster.filter(fit & ~shared).height) != (14423, 7533):
        raise ValueError("Randomized roster or fit/held user separation changed")
    eligible = roster.filter(pl.col("width").is_between(5, 50) & ~shared)
    frame = full.join(eligible.select("feed_id"), on="feed_id", how="semi", maintain_order="left")
    feed, item = (frame[k].to_numpy() for k in KEYS)
    y = frame["target"].to_numpy().astype(np.int8)
    ids, starts, widths = np.unique(feed, return_index=True, return_counts=True)
    t = frame["timestamp"].to_numpy()[starts]
    user = frame["user_id"].to_numpy()[starts]
    wave = np.where(t <= FIT_END, 0, np.where(t <= TUNE_END, 1, 2)).astype(np.int8)
    if (sum(wave == 1), sum(wave == 2)) != (844, 2015):
        raise ValueError("Held short-feed slices changed")
    raw = frame.select(SCORES).to_numpy()
    ranks = np.stack([ordinal(feed, item, v) for v in raw.T], axis=1)
    base = ordinal(feed, item, ranks[:, :3].sum(axis=1))
    held = np.repeat(wave != 0, widths)
    archive = pl.read_parquet(R02 / "ensemble-validation.parquet").sort(KEYS)
    archive = archive.join(frame.filter(held).select(KEYS), on=KEYS, how="semi", maintain_order="left")
    if not frame.filter(held).select(*KEYS, "target").equals(archive.select(*KEYS, "target")):
        raise ValueError("Held labels or keys differ from archived r02")
    np.testing.assert_array_equal(base[held], archive["score"].to_numpy())
    owner, first, other = proposals(base, ranks[:, 3:].T, feed, item, starts, widths)
    _, common = pair_features(frame, raw, ranks, base, starts, widths, owner, first, other)
    candidates = np.union1d(first, other)
    keys = frame[candidates].select(KEYS)
    keys.write_parquet(directory / "candidate-keys.parquet")
    reference = json.loads((ROOT / "experiments/target_039/top_candidate_sources/results.json").read_text())["support"]
    ndcg = per_feed_ndcg(feed, y, base)[1]
    discounts = 1 / np.log2(np.arange(widths.max()) + 2)
    positives = np.add.reduceat(y, starts).astype(int)
    if positives.min() <= 0:
        raise ValueError("Unexpected empty-positive randomized feed")
    ideal = np.r_[0, discounts.cumsum()][positives]
    position = (widths[owner] - base[other]).astype(int)
    impact = 1 - discounts[position]
    outcome = y[other] - y[first]
    oracle = np.zeros(len(ids))
    np.maximum.at(oracle, owner, outcome * impact / ideal[owner])
    for i, name in ((1, "early_short"), (2, "late_short")):
        a = reference[name]
        np.testing.assert_allclose([ndcg[wave == i].mean(), oracle[wave == i].mean()],
                                   [a["r02"], a["best_possible_r02_cb_lgb"]], rtol=0, atol=1e-10)
    np.savez_compressed(directory / "pairs.npz", ids=ids, feed=feed, item=item,
                        clusters=np.where(user > 0, user, -1 - ids.astype(np.int64)),
                        y=y, wave=wave, base=base, widths=widths, starts=starts,
                        candidates=candidates, owner=owner, first=first, other=other,
                        impact=impact, ideal=ideal, common=common.astype(np.float32))
    receipt = {"short_feeds": np.bincount(wave).tolist(), "pairs": len(owner),
               "unique_candidates_for_encoding": len(candidates),
               "pairs_sha256": digest(directory / "pairs.npz"), "keys_sha256": digest(directory / "candidate-keys.parquet")}
    (directory / "prepared.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


def read_encoder(path, targets):
    with np.load(path, allow_pickle=False) as predictions:
        keys = pl.DataFrame({k: predictions[k] for k in KEYS})
        if keys.unique().height != keys.height:
            raise ValueError(f"Duplicate encoder keys in {path}")
        aligned = targets.cast(keys.schema).join(keys.with_row_index("index"), on=KEYS,
                                                 how="left", validate="1:1", maintain_order="left")
        if aligned["index"].null_count():
            raise ValueError(f"Missing candidates in {path}")
        order = aligned["index"].to_numpy()
        values = {}
        for name, size in (("real_scalar", 1), ("real_vector", 16), ("shuffled_vector", 16)):
            v = predictions[name]
            if size == 1 and v.ndim == 1:
                v = v[:, None]
            if v.shape != (len(keys), size) or not np.isfinite(v).all():
                raise ValueError(f"Invalid {name} in {path}")
            values[name] = v[order].astype(np.float32)
        s = predictions["supported"]
        if s.shape != (len(keys),) or not np.isin(s, (0, 1)).all():
            raise ValueError(f"Invalid support in {path}")
        return s[order].astype(bool), values


def fit_arm(matrix, train, outcome, weights, threads):
    model = lgb.train({**HEAD, "num_threads": threads},
                      lgb.Dataset(matrix[train], label=1 + outcome[train], weight=weights[train]),
                      num_boost_round=ROUNDS)
    p = model.predict(matrix, num_threads=threads)
    if p.shape != (len(matrix), 3) or not np.isfinite(p).all():
        raise ValueError("Invalid three-way probabilities")
    return p[:, 2] - p[:, 0]


def pair_extension(values, first, other):
    return np.column_stack((values[first], values[other], values[other] - values[first]))


def common_history(directory, targets):
    history = pl.read_parquet(directory / "history-common.parquet").sort(KEYS)
    if not targets.equals(history.select(KEYS)):
        raise ValueError("Historical aggregates must cover the frozen candidate keys exactly")
    fields = [k for k in history.columns if k not in KEYS]
    if not fields or any(not k.startswith("hc_") or not history.schema[k].is_numeric() for k in fields):
        raise ValueError("Expected only pre-feed numeric hc_ inputs")
    values = history.select(fields).to_numpy().astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Invalid values in common history features")
    return fields, values


def seal(directory):
    targets = pl.read_parquet(directory / "candidate-keys.parquet")
    fields, _ = common_history(directory, targets)
    sealed = {"common_history_fields": fields, "common_history_sha256": digest(directory / "history-common.parquet"),
              "evaluation_sha256": digest(Path(__file__)), "head": HEAD, "rounds": ROUNDS, "seeds": SEEDS,
              "unsupported_pair_prediction": "all arms use the common head prediction",
              "seed_ensemble": "mean expected signed label difference before one swap per feed"}
    path = directory / "sealed.json"
    content = json.dumps(sealed, indent=2) + "\n"
    if path.exists() and path.read_text() != content:
        raise ValueError("An existing evaluation specification differs")
    path.write_text(content)
    print(content, flush=True)


def score_decision(d, expected):
    ids, owner, first, other = (d[k] for k in ("ids", "owner", "first", "other"))
    chosen = choose(expected * d["impact"], owner, other, len(ids))
    swap = chosen >= 0
    picked = chosen[swap]
    rank = d["base"].copy()
    rank[first[picked]], rank[other[picked]] = rank[other[picked]], rank[first[picked]]
    key, values = per_feed_ndcg(d["feed"], d["y"], rank)
    np.testing.assert_array_equal(key, ids)
    original = d["leaders"]
    new = original.copy()
    new[swap] = other[picked]
    top_delta = d["y"][new] - d["y"][original]
    formula = np.zeros(len(ids))
    formula[swap] = top_delta[swap] * d["impact"][picked] / d["ideal"][swap]
    np.testing.assert_allclose(values - d["baseline_ndcg"], formula, atol=1e-12, rtol=0)
    return {"ndcg": values, "top": d["y"][new], "winner": d["item"][new],
            "swap": swap, "top_delta": top_delta}


def summarize(d, decisions):
    output = {}
    for number, name in ((1, "early"), (2, "late")):
        mask = d["wave"] == number
        clusters = d["clusters"][mask]
        reference = d["baseline_ndcg"][mask]
        output[name] = result = {"feeds": int(mask.sum()), "r02_ndcg": float(reference.mean()),
                                 "r02_positive_top": int(d["y"][d["leaders"]][mask].sum()), "arms": {}}
        for arm, view in decisions.items():
            change = view["top_delta"][mask]
            result["arms"][arm] = {
                "exchanges": int(view["swap"][mask].sum()), "fixed": int((change > 0).sum()),
                "spoiled": int((change < 0).sum()), "positive_top": int(view["top"][mask].sum()),
                "positive_top_fraction": float(view["top"][mask].mean()),
                "ndcg": float(view["ndcg"][mask].mean()),
                "vs_r02": paired_bootstrap(view["ndcg"][mask] - reference, clusters),
            }
        result["real_vector_vs"] = {arm: paired_bootstrap((decisions["real_vector"]["ndcg"] -
                                                          decisions[arm]["ndcg"])[mask], clusters)
                                    for arm in ARMS if arm != "real_vector"}
    return output


def evaluate(directory, predictions, output, threads):
    receipt = json.loads((directory / "prepared.json").read_text())
    if (receipt["pairs_sha256"] != digest(directory / "pairs.npz") or
            receipt["keys_sha256"] != digest(directory / "candidate-keys.parquet")):
        raise ValueError("Prepared data differs from the frozen roster")
    with np.load(directory / "pairs.npz", allow_pickle=False) as f:
        d = dict(f)
    targets = pl.read_parquet(directory / "candidate-keys.parquet")
    sealed = json.loads((directory / "sealed.json").read_text())
    if (sealed["common_history_sha256"] != digest(directory / "history-common.parquet")
            or sealed["evaluation_sha256"] != digest(Path(__file__))):
        raise ValueError("Common historical features or evaluator differ from the frozen specification")
    _, history = common_history(directory, targets)
    first, other, owner = (d[k] for k in ("first", "other", "owner"))
    f_index, o_index = [np.searchsorted(d["candidates"], row) for row in (first, other)]
    base_features = np.column_stack((d["common"], pair_extension(history, f_index, o_index)))
    d["baseline_ndcg"] = per_feed_ndcg(d["feed"], d["y"], d["base"])[1]
    d["leaders"] = np.flatnonzero(d["base"] == np.repeat(d["widths"], d["widths"]))
    outcome = d["y"][other] - d["y"][first]
    seed_scores, seed_reports, support, candidate_support = {}, {}, None, None
    output.mkdir(parents=True, exist_ok=True)
    held = d["wave"] != 0
    views = {"feed_id": d["ids"][held], "wave": d["wave"][held], "user_cluster": d["clusters"][held],
             "r02_ndcg": d["baseline_ndcg"][held], "r02_positive_top": d["y"][d["leaders"]][held],
             "r02_winner": d["item"][d["leaders"]][held]}
    for seed in SEEDS:
        path = predictions / f"seed-{seed}.npz"
        seed_support, features = read_encoder(path, targets)
        if candidate_support is not None:
            np.testing.assert_array_equal(seed_support, candidate_support)
        candidate_support = seed_support
        paired = candidate_support[f_index] & candidate_support[o_index]
        support = paired
        train = d["wave"][owner] == 0
        if not np.array_equal(np.unique(outcome[train]), [-1, 0, 1]):
            raise ValueError("All three pair outcomes required in train")
        count = np.bincount(owner, minlength=len(d["ids"]))
        weights = 1 / (d["ideal"][owner] * count[owner])
        common = np.column_stack((base_features, candidate_support[f_index], candidate_support[o_index]))
        scores = {}
        for arm in ARMS:
            if arm == "base" and seed_scores:
                scores[arm] = seed_scores[SEEDS[0]][arm]
                continue
            x = common
            if arm != "base":
                extra = pair_extension(features[arm], f_index, o_index)
                extra[~support] = 0
                x = np.column_stack((common, extra))
            scores[arm] = fit_arm(x, train, outcome, weights, threads)
            if arm != "base":
                scores[arm][~support] = scores["base"][~support]
        seed_scores[seed] = scores
        seed_reports[str(seed)] = {"prediction_sha256": digest(path)}
    seed_scores["mean"] = {a: np.mean([seed_scores[s][a] for s in SEEDS], axis=0) for a in ARMS}
    for seed, scores in seed_scores.items():
        decisions = {a: score_decision(d, score) for a, score in scores.items()}
        seed_reports.setdefault(str(seed), {})["splits"] = summarize(d, decisions)
        for a, view in decisions.items():
            for k in ("winner", "ndcg", "top"):
                views[f"{seed}_{a}_{k}"] = view[k][held]
    per_feed_path = output / "per_feed.parquet"
    pl.DataFrame(views).write_parquet(per_feed_path)
    supported_per_feed = np.bincount(owner[support], minlength=len(d["ids"]))
    eligible = {str(i): {"all_pairs": int((d["wave"][owner] == i).sum()),
                         "supported_pairs": int((support & (d["wave"][owner] == i)).sum()),
                         "feeds_with_supported_pairs": int(((d["wave"] == i) & (supported_per_feed > 0)).sum())}
                for i in range(3)}
    report = {"seeds": SEEDS, "head": HEAD, "rounds": ROUNDS, "input": receipt, "specification": sealed,
              "common_pair_features": common.shape[1], "eligible": eligible,
              "per_feed_sha256": digest(per_feed_path), "results": seed_reports}
    (output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name, wave in seed_reports["mean"]["splits"].items():
        print(name, [(a, v["fixed"], v["spoiled"], v["vs_r02"]["delta_ndcg"]) for a, v in wave["arms"].items()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "seal", "evaluate"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.output, args.threads)
    elif args.stage == "seal":
        seal(args.output)
    elif args.input is None or args.predictions is None:
        parser.error("evaluate requires --input and --predictions")
    else:
        evaluate(args.input, args.predictions, args.output, args.threads)

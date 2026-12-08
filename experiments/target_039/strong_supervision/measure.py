"""Test shared-choice production targets against matched student controls."""

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(HERE.parent / "new_signal")]
from positive_regimes import (
    FIT_END,
    R02,
    TUNE_END,
    design,
    load_frame,
    ordinal,
    paired_bootstrap,
    per_feed_ndcg,
    score_frame,
)
from experiments.target_039.learner.context import normalize, retrieve, vectors

PRODUCTION = Path("/tmp/avito-ml-cup-2026/neural-raw/train")
RANDOMIZED = Path("/tmp/avito-model-plan/real_val")
KEYS = ("feed_id", "item_id")
NUMERIC = ("f1", "f2", "f3", "f4", "f5")
COLUMNS = (
    "feed_id",
    "timestamp",
    "user_id",
    "user_embedding",
    "item_id",
    "category_id",
    "item_id__embedding_idx",
    "target",
    *NUMERIC,
)
SEED = 20261119
MASS = 0.20
STUDENT_ROUNDS = 80


def read(paths, production):
    columns = (*COLUMNS, "pos") if production else COLUMNS
    return pl.scan_parquet(paths).select(columns)


def row_data(row, embeddings):
    ids = np.asarray(row["item_id"], dtype=np.int32)
    category = np.asarray(row["category_id"], dtype=np.int32)
    y = np.asarray(row["target"], dtype=np.int8)
    image, norm = retrieve(embeddings, row["item_id__embedding_idx"])
    known = (ids > 0) & (category > 0) & (norm > 0)
    user, _ = normalize(np.asarray(row["user_embedding"], dtype=np.float32))
    raw = np.column_stack([np.asarray(row[f], dtype=np.float32) for f in NUMERIC])
    raw = np.nan_to_num(raw, posinf=0, neginf=0).clip(-50, 50)
    return ids, category, y, known, image, user, raw


def pair_features(image, user, raw, a, b):
    xa, xb = image[a], image[b]
    products = (xa * xb).reshape(-1, 8, 16).sum(axis=2)
    user_a, user_b = xa @ user, xb @ user
    x = np.column_stack(
        (
            products.sum(axis=1),
            products,
            user_a,
            user_b,
            user_b - user_a,
            np.abs(raw[b] - raw[a]),
            raw[b] - raw[a],
        )
    )
    return x.astype(np.float32)


def examples(frame, embeddings, production):
    rows, metadata, positions = [], [], []
    rng = np.random.default_rng(SEED)
    for row in frame.filter(pl.col("target").list.sum() >= 2).iter_rows(named=True):
        ids, cats, y, known, image, user, raw = row_data(row, embeddings)
        if production:
            pos = np.asarray(row["pos"], dtype=np.int32)
            known &= pos.max() - pos >= 3
        positive = np.flatnonzero(known & (y == 1))
        pairs = []
        for anchor in positive:
            same = known & (cats == cats[anchor]) & (ids != ids[anchor])
            negatives = np.flatnonzero(same & (y == 0))
            if not len(negatives):
                continue
            for chosen in np.flatnonzero(same & (y == 1)):
                controls = negatives[ids[negatives] != ids[chosen]]
                if not len(controls):
                    continue
                if production:
                    gap = np.abs(pos[controls] - pos[chosen])
                    nearest = np.lexsort((ids[controls], gap))[0]
                    if gap[nearest] > 8:
                        continue
                    negative = controls[nearest]
                    positions.append(int(gap[nearest]))
                else:
                    negative = rng.choice(controls)
                pairs.append((anchor, chosen, negative))
        if pairs:
            a, b, n = np.asarray(pairs, dtype=np.int32).T
            positive_rows = pair_features(image, user, raw, a, b)
            negative_rows = pair_features(image, user, raw, a, n)
            rows.append(np.stack((positive_rows, negative_rows), axis=1))
            metadata.extend(
                (row["feed_id"], row["user_id"], row["timestamp"]) for _ in pairs
            )
    if not rows:
        raise ValueError("No shared-choice pairs available")
    return np.concatenate(rows), np.asarray(metadata, dtype=np.int64), positions


def teacher_fit(data, threads):
    features = data.reshape(-1, data.shape[-1])
    dataset = lgb.Dataset(features, np.tile([1, 0], len(data)))
    config = dict(
        objective="binary",
        max_depth=5,
        num_leaves=23,
        min_data_in_leaf=125,
        learning_rate=0.05,
        lambda_l2=4,
        seed=SEED,
        num_threads=threads,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )
    return lgb.train(config, dataset, num_boost_round=96)


def compare_teacher(model, pairs, meta):
    logits = model.predict(pairs.reshape(-1, pairs.shape[-1]), raw_score=True)
    learned = np.diff(-logits.reshape(-1, 2), axis=1).ravel()
    cosine = pairs[:, 0, 0] - pairs[:, 1, 0]
    learned_hit = (learned > 0) + 0.5 * (learned == 0)
    cosine_hit = (cosine > 0) + 0.5 * (cosine == 0)
    feeds, starts, sizes = np.unique(meta[:, 0], return_index=True, return_counts=True)
    if (np.diff(meta[:, 0]) < 0).any():
        order = np.argsort(meta[:, 0], kind="stable")
        meta, learned_hit, cosine_hit = (
            meta[order],
            learned_hit[order],
            cosine_hit[order],
        )
        starts = np.r_[0, sizes.cumsum()[:-1]]
    users = meta[starts, 1]
    cluster = np.where(users > 0, users, -feeds - 1)
    learned_feed, cosine_feed = (
        np.add.reduceat(hits, starts) / sizes for hits in (learned_hit, cosine_hit)
    )
    difference = paired_bootstrap(learned_feed - cosine_feed, cluster)
    difference["delta_accuracy"] = difference.pop("delta_ndcg")
    return {
        "pairs": len(pairs),
        "feeds": len(feeds),
        "learned_accuracy": float(learned_feed.mean()),
        "cosine_accuracy": float(cosine_feed.mean()),
        "learned_minus_cosine": difference,
    }


def soft_targets(frame, images, model):
    indexed_batches = []
    seen_anchors = 0
    for row in frame.iter_rows(named=True):
        ids, category, y, known, image, user, raw = row_data(row, images)
        a = np.flatnonzero(known & (y == 1))
        hard = y.astype(np.float64) / y.sum()
        uniform = hard.copy()
        weighted = hard.copy()
        alternatives = []
        for anchor in a:
            eligible = np.flatnonzero(known & (y == 0) & (category == category[anchor]))
            if len(eligible) >= 2:
                alternatives.append((anchor, eligible))
        if alternatives:
            seen_anchors += len(alternatives)
            lengths = [len(indices) for _, indices in alternatives]
            partners = np.concatenate([indices for _, indices in alternatives])
            active = np.repeat([anchor for anchor, _ in alternatives], lengths)
            x = pair_features(image, user, raw, active, partners)
            indexed_batches.append(
                (row["feed_id"], ids, hard, uniform, weighted, alternatives, x)
            )
        else:
            indexed_batches.append(
                (row["feed_id"], ids, hard, uniform, weighted, [], None)
            )

    pair_matrix = np.concatenate([x for *_, x in indexed_batches if x is not None])
    logits = model.predict(pair_matrix, raw_score=True)
    output = []
    cursor = 0
    for feed, ids, hard, uniform, weighted, alternatives, x in indexed_batches:
        for anchor, indices in alternatives:
            end = cursor + len(indices)
            mass = MASS * hard[anchor]
            uniform[anchor] -= mass
            uniform[indices] += mass / len(indices)
            weighted[anchor] -= mass
            weighted[indices] += mass * softmax(logits[cursor:end])
            cursor = end
        output.append(
            pl.DataFrame(
                {
                    "feed_id": np.full(len(ids), feed, dtype=np.int32),
                    "item_id": ids,
                    "hard": hard,
                    "same_category": uniform,
                    "teacher": weighted,
                }
            )
        )
    if cursor != len(logits):
        raise ValueError("Teacher probabilities differ from target partners")
    return pl.concat(output).sort(KEYS), seen_anchors


def objective(anchor, positive, starts, sizes):
    groups = np.repeat(np.arange(len(sizes)), sizes)
    np.testing.assert_allclose(np.add.reduceat(positive, starts), 1.0, atol=1e-12)

    def listnet(extra, _):
        live = anchor + extra
        stable = live - np.maximum.reduceat(live, starts)[groups]
        exp = np.exp(stable)
        p = exp / np.add.reduceat(exp, starts)[groups]
        return (p - positive) * 64, (p * (1 - p)).clip(min=1e-8) * 64

    return listnet


def eval_student(soft, threads):
    source, nn = load_frame()
    data = design(source, nn)
    times, users = data["times"], data["users"]
    is_fit = times <= FIT_END
    fit_rows = is_fit[data["row_group"]]
    cov = source.filter(fit_rows).select(KEYS)
    if not cov.equals(soft.select(KEYS)):
        raise ValueError("Train candidates differ from OOF prediction keys")
    np.testing.assert_array_equal(
        soft["hard"].to_numpy() > 0, data["candidate_labels"][fit_rows] > 0
    )
    np.testing.assert_array_equal(
        data["exact_r02"][~fit_rows],
        score_frame(R02 / "ensemble-validation.parquet", source.filter(~fit_rows)),
    )
    sizes = data["groups"][is_fit]
    starts = np.r_[0, sizes.cumsum()[:-1]]
    feature_matrix = np.asarray(data["matrix"], dtype=np.float32)
    x_fit, x_held = feature_matrix[fit_rows], feature_matrix[~fit_rows]
    dataset = lgb.Dataset(
        x_fit, np.zeros(len(x_fit), dtype=np.float32), free_raw_data=False
    )
    anchor = data["anchor"]
    feed, item = (key[~fit_rows] for key in data["keys"])
    y = data["candidate_labels"][~fit_rows]
    base = data["exact_r02"][~fit_rows]
    feed_order, metric = per_feed_ndcg(feed, y, base)
    np.testing.assert_array_equal(feed_order, data["feed_ids"][~is_fit])
    metrics = {"r02": metric}
    for arm in ("hard", "same_category", "teacher"):
        target = soft[arm].to_numpy()
        params = dict(
            objective=objective(anchor[fit_rows], target, starts, sizes),
            num_leaves=31,
            min_data_in_leaf=256,
            learning_rate=0.035,
            lambda_l2=6.0,
            max_bin=127,
            metric="None",
            num_threads=threads,
            seed=SEED,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
        booster = lgb.train(params, dataset, num_boost_round=STUDENT_ROUNDS)
        changed = ordinal(feed, item, anchor[~fit_rows] + booster.predict(x_held))
        _, metrics[arm] = per_feed_ndcg(feed, y, changed)
        print(json.dumps({"student": arm, "held_feeds": len(metric)}), flush=True)
    contrasts = (
        ("hard", "r02"),
        ("same_category", "r02"),
        ("teacher", "r02"),
        ("same_category", "hard"),
        ("teacher", "same_category"),
        ("teacher", "hard"),
    )
    result = {}
    held_time, held_user = times[~is_fit], users[~is_fit]
    for name, mask in (("tune", held_time <= TUNE_END), ("late", held_time > TUNE_END)):
        result[name] = {
            "feeds": int(mask.sum()),
            "ndcg": {k: float(v[mask].mean()) for k, v in metrics.items()},
            "comparisons": {
                f"{a}_minus_{b}": paired_bootstrap(
                    (metrics[a] - metrics[b])[mask], held_user[mask]
                )
                for a, b in contrasts
            },
        }
    return result


def run(output, threads):
    production = sorted((PRODUCTION / "impressions").glob("*.parquet"))
    if len(production) != 16:
        raise ValueError("Expected fixed 16 production shards")
    train_paths = [path for index, path in enumerate(production) if index % 4 != 3]
    hold_paths = [path for index, path in enumerate(production) if index % 4 == 3]
    production_end = (
        pl.scan_parquet(production).select(pl.col("timestamp").max()).collect().item()
    )
    randomized = read(sorted((RANDOMIZED / "impressions").glob("*.parquet")), False)
    feeds = randomized.sort("feed_id").collect()
    if production_end >= feeds["timestamp"].min():
        raise ValueError("Production examples must precede randomized feeds")
    images = vectors(PRODUCTION)
    source = read(train_paths, True).collect()
    train_pairs, train_meta, offsets = examples(source, images, True)
    teacher = teacher_fit(train_pairs, threads)
    print(json.dumps({"teacher_fit_pairs": len(train_pairs)}), flush=True)
    hold_pairs, hold_meta, _ = examples(read(hold_paths, True).collect(), images, True)
    production_result = compare_teacher(teacher, hold_pairs, hold_meta)
    del images, source

    images = vectors(RANDOMIZED)
    fit = feeds.filter(pl.col("timestamp") <= FIT_END)
    held = feeds.filter(pl.col("timestamp") > FIT_END)
    if (len(fit), len(held)) != (7543, 6880):
        raise ValueError("Expected chronological randomized split")
    pairs, metadata, _ = examples(held, images, False)
    early = metadata[:, 2] <= TUNE_END
    teacher_result = {
        "production_held": production_result,
        "tune": compare_teacher(teacher, pairs[early], metadata[early]),
        "late": compare_teacher(teacher, pairs[~early], metadata[~early]),
    }
    print(json.dumps({"teacher_diagnostics": teacher_result}), flush=True)
    soft, anchors = soft_targets(fit, images, teacher)
    stats = {
        "teacher_fit_pairs": len(train_pairs),
        "teacher_fit_feeds": int(np.unique(train_meta[:, 0]).size),
        "teacher_fit_median_negative_match_gap": float(np.median(offsets)),
        "teacher_fit_files": [p.name for p in train_paths],
        "teacher_hold_files": [p.name for p in hold_paths],
        "randomized_fit_anchors": anchors,
        "randomized_fit_positive_rows": int(soft["hard"].gt(0).sum()),
        "randomized_fit_same_category_pseudolabel_rows": int(
            (soft["hard"].eq(0) & soft["teacher"].gt(0)).sum()
        ),
        "randomized_fit_reallocated_mass": float(
            soft.filter(pl.col("hard").eq(0))["teacher"].sum() / len(fit)
        ),
    }
    print(json.dumps(stats), flush=True)
    results = {
        "settings": stats,
        "teacher": teacher_result,
        "student": eval_student(soft, threads),
    }
    output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.threads)

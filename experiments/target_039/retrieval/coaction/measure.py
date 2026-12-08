"""Probe whether train-only same-feed co-action moments improve dense listing affinity."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
module = importlib.util.spec_from_file_location(
    "retrieval_common", HERE.parent / "measure.py"
)
common = importlib.util.module_from_spec(module)
module.loader.exec_module(common)

KEYS = common.KEYS
VECTOR_INDEX = "item_id__embedding_idx"
F_NUMERIC = tuple(f"f{i}" for i in range(1, 6))
FEATURES = ("cosine_mean", "cosine_max", "coaction_mean", "coaction_max")


def cached_vectors(frame, root):
    indices = frame[VECTOR_INDEX].explode().drop_nulls()
    used = indices.filter(indices >= 0).unique().sort().to_numpy()
    table = common.load_vectors(root)
    out = np.empty((len(used), table.shape[1]), dtype=np.float32)
    for start in range(0, len(used), 65536):
        selected = slice(start, start + 65536)
        out[selected] = common.unit(table[used[selected]].astype(np.float32))
    mapping = np.full(len(table) + 1, -1, dtype=np.int32)
    mapping[used] = np.arange(len(used), dtype=np.int32)
    return mapping, out


def source_pairs(root):
    shards = sorted((root / "impressions").glob("*.parquet"))
    conditions = (pl.col("user_id") > 0) & (pl.col("target").list.sum() >= 2)
    source = (
        pl.scan_parquet(shards)
        .filter(conditions)
        .select(
            "feed_id",
            "user_id",
            "timestamp",
            "item_id",
            VECTOR_INDEX,
            "category_id",
            "target",
            "pos",
            *F_NUMERIC,
        )
        .sort("feed_id")
        .collect()
    )
    mapping, vectors = cached_vectors(source, root)
    score_features, first, second, negative, users = [], [], [], [], []
    observed = 0
    for _, user, _, item, idx, category, target, pos, *numeric in source.iter_rows():
        items = np.asarray(item)
        group = np.asarray(category)
        v_idx = mapping[np.asarray(idx)]
        labeled = np.asarray(target)
        position = np.asarray(pos)
        flags = (items > 0) & (v_idx >= 0) & (vectors[v_idx] != 0).any(1)
        positive = np.flatnonzero((labeled == 1) & flags)
        if len(positive) < 2:
            continue
        observed += 1
        positive = positive[np.argsort(position[positive], kind="stable")][:4]
        last_action = position[labeled == 1].max()
        features = np.nan_to_num(np.asarray(numeric, dtype=np.float32).T)
        mask = (labeled == 0) & flags & (position < last_action)
        for pair_index, actual in enumerate(positive):
            anchor = positive[pair_index - 1]
            if items[actual] == items[anchor]:
                continue
            candidates = np.flatnonzero(
                mask
                & (group == group[actual])
                & (items != items[actual])
                & (items != items[anchor])
            )
            if not len(candidates):
                continue
            x = vectors[v_idx[anchor]]
            positive_cosine = float(x @ vectors[v_idx[actual]])
            negative_cosines = vectors[v_idx[candidates]] @ x
            numeric_distance = np.abs(features[candidates] - features[actual]).mean(1)
            separation = np.abs(
                np.log1p(position[candidates]) - np.log1p(position[actual])
            )
            distance = (
                separation
                + numeric_distance
                + 3 * np.abs(negative_cosines - positive_cosine)
            )
            index = int(np.argmin(distance))
            bad = candidates[index]
            first.append(v_idx[anchor])
            second.append(v_idx[actual])
            negative.append(v_idx[bad])
            users.append(user)
            score_features.append(
                [
                    float(separation[index]),
                    abs(float(negative_cosines[index]) - positive_cosine),
                ]
            )
    info = {
        "source_shards": len(shards),
        "source_feeds_with_two_recorded_actions": len(source),
        "source_feeds_with_two_nonmissing_vectors": observed,
        "source_max_timestamp": source["timestamp"].max(),
        "matched_pairs": len(users),
        "median_gap_log_position_and_cosine": np.median(
            score_features, axis=0
        ).tolist(),
    }
    return vectors[first], vectors[second], vectors[negative], np.asarray(users), info


def compare(values):
    return float(((values > 0) + 0.5 * (values == 0)).mean())


def train_geometry():
    a, b, c, users, info = source_pairs(common.TRAIN)
    hold = ((users.astype(np.uint64) * 2654435761) % 101) < 10
    train = ~hold
    diff = b - c
    cosine = np.einsum("ij,ij->i", a, diff)
    residual = diff - cosine[:, None] * a
    block = a[train].T @ residual[train] / train.sum()
    moment = (block + block.T) / 2
    errors = (a[train], b[train], c[train])
    scatter = sum(x.T @ x for x in errors) / (3 * train.sum())
    whitener = common.invsqrt(scatter)
    weight = whitener @ moment @ whitener
    weight -= np.eye(len(weight)) * np.trace(weight) / len(weight)
    score = np.einsum("ij,ij->i", a[hold] @ weight, diff[hold])
    info.update(
        {
            "train_pairs": int(train.sum()),
            "heldout_pairs": int(hold.sum()),
            "heldout_users": int(len(np.unique(users[hold]))),
            "heldout_correct_cosine": compare(cosine[hold]),
            "heldout_correct_coaction": compare(score),
        }
    )
    return weight.astype(np.float32), info


def archived_scores(frame):
    early = frame["timestamp"].to_numpy() <= common.FIT_END
    scores = np.empty((len(frame), 3), dtype=np.float64)
    for flag in (True, False):
        pick = early == flag
        scores[pick] = common.load_scores(frame.filter(pl.Series(pick)), flag)
    feed, item = (frame[k].to_numpy() for k in KEYS)
    return np.column_stack(
        [common.ordinal(feed, item, score) for score in scores.T]
    ).mean(1)


def score_slates(root, weight, source_time):
    source = (
        pl.scan_parquet(sorted((root / "impressions").glob("*.parquet")))
        .select(*KEYS, VECTOR_INDEX, "timestamp", "user_id", "target")
        .collect()
    )
    if source["timestamp"].min() <= source_time:
        raise ValueError("Production observations must precede all validation data")
    mapping, vectors = cached_vectors(source, root)
    table = source.explode("item_id", VECTOR_INDEX, "target").sort(KEYS)
    rank = archived_scores(table)
    feed = table["feed_id"].to_numpy()
    item = table["item_id"].to_numpy()
    _, starts, counts = np.unique(feed, return_index=True, return_counts=True)
    row_map = mapping[table[VECTOR_INDEX].to_numpy()]
    signal = np.zeros((len(table), 4), dtype=np.float32)
    supported = np.zeros(len(table), dtype=bool)
    for start, size in zip(starts, counts):
        span = slice(start, start + size)
        data = vectors[row_map[span]]
        valid = (row_map[span] >= 0) & data.any(1) & (item[span] > 0)
        if valid.sum() < 2:
            continue
        preference = np.lexsort((item[span], -rank[span]))
        anchors = preference[valid[preference]][:6]
        allowed = (np.arange(size)[:, None] != anchors) & valid[:, None]
        # Used prefix of 5 plus a spare when the candidate is itself one of them.
        allowed &= np.cumsum(allowed, axis=1) <= 5
        w = np.exp2(-np.arange(len(anchors), dtype=np.float32) / 2)
        normalized = allowed * w[None, :]
        normalized /= np.maximum(normalized.sum(1, keepdims=True), 1e-9)
        affinities = (data @ data[anchors].T, (data @ weight) @ data[anchors].T)
        for i, values in enumerate(affinities):
            signal[span, i * 2] = (normalized * values).sum(1)
            signal[span, i * 2 + 1] = np.where(allowed, values, -np.inf).max(1)
        signal[span][~valid] = 0
        supported[span] = valid
    return table.with_columns(
        *(pl.Series(name, values) for name, values in zip(FEATURES, signal.T)),
        pl.Series("supported", supported),
    )


def evaluate(table):
    fit = table.filter(pl.col("timestamp") <= common.FIT_END)
    val = table.filter(pl.col("timestamp") > common.FIT_END)
    xf, _, fit_starts, fit_counts = common.design(fit, True, FEATURES)
    xv, base_ranks, starts, counts = common.design(val, False, FEATURES)
    feed, item, target, user, time = (
        val[k].to_numpy() for k in (*KEYS, "target", "user_id", "timestamp")
    )
    r02 = common.ordinal(feed, item, base_ranks)
    checked = pl.read_parquet(common.R02 / "ensemble-validation.parquet").sort(KEYS)
    np.testing.assert_array_equal(r02, checked["score"])
    ranked = {"r02": r02}
    limit = {"cosine_control": 7, "coaction": 9}
    weights = {}
    for arm, n in limit.items():
        w = common.fit_logit(
            xf[:, :n], fit_starts, fit_counts, fit["target"].to_numpy()
        )
        weights[arm] = w.tolist()
        ranked[arm] = common.ordinal(feed, item, xv[:, :n] @ w)
    lookup = val["coaction_mean"].to_numpy()
    fixed = np.concatenate(
        [rankdata(lookup[s : s + n]) for s, n in zip(starts, counts)]
    )
    ranked["blend05"] = common.ordinal(feed, item, 0.95 * base_ranks + 0.05 * fixed)
    metrics = {
        arm: common.per_feed_ndcg(feed, target, score)[1]
        for arm, score in ranked.items()
    }
    clusters = np.where(
        user[starts] > 0, user[starts], -feed[starts].astype(np.int64) - 1
    )
    early = time[starts] <= common.TUNE_END
    return {
        "coefficients": weights,
        "slices": {
            part: {
                "supported_fraction": val.filter(pl.Series(np.repeat(pick, counts)))[
                    "supported"
                ].mean(),
                "ndcg": {
                    arm: float(value[pick].mean()) for arm, value in metrics.items()
                },
                "differences": {
                    f"{arm}_vs_{control}": common.paired_statistics(
                        (metrics[arm] - metrics[control])[pick], clusters[pick]
                    )
                    for arm, control in (
                        ("cosine_control", "r02"),
                        ("coaction", "r02"),
                        ("coaction", "cosine_control"),
                        ("blend05", "r02"),
                    )
                },
            }
            for part, pick in (("early", early), ("late", ~early))
        },
    }


if __name__ == "__main__":
    weights, info = train_geometry()
    print(json.dumps(info), flush=True)
    features = score_slates(common.VAL, weights, info["source_max_timestamp"])
    if not features.select(
        pl.all_horizontal(pl.col(FEATURES).is_finite()).all()
    ).item():
        raise ValueError("Nonfinite affinity feature")
    result = evaluate(features)
    output = {"training": info, "evaluation": result}
    (HERE / "results.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps({k: v["ndcg"] for k, v in result["slices"].items()}), flush=True)

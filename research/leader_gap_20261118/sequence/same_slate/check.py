"""Older-history discrimination against unseen-in-window same-slate alternatives."""

from collections import Counter
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
RULES = ["uniform", "max_user_cosine", "match_user_cosine"]
FIELDS = [
    "timestamp",
    "feed_id",
    "user_id",
    "user_embedding",
    "item_id",
    "item_id__embedding_idx",
    "category_id",
    "history__item_id",
    "history__item_id__embedding_idx",
    "history__category_id",
]
SEED = 20261118


def read_split(root, columns, condition):
    return (
        pl.scan_parquet(sorted((root / "impressions").glob("*.parquet")))
        .filter(condition)
        .select(columns)
        .collect(engine="streaming")
    )


def normalized(vectors):
    x = np.asarray(vectors, dtype=np.float64)
    scale = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(1e-12, scale)


def compare_feed(row, embeddings):
    history = row["history__item_id"]
    indices = row["history__item_id__embedding_idx"]
    categories = row["history__category_id"]
    if not history or history[0] <= 0 or indices[0] < 0 or categories[0] <= 0:
        return "unknown_recent_event", None
    if history[0] in history[1:]:
        return "recent_event_repeats", None
    if not any(row["user_embedding"] or []):
        return "no_user_vector", None
    target = normalized(embeddings[indices[0]])
    if not target.any():
        return "unknown_recent_event", None

    unique = {}
    for item, index in zip(history[1:256], indices[1:256]):
        if item > 0 and index >= 0 and item not in unique and embeddings[index].any():
            unique[item] = index
            if len(unique) == 8:
                break
    if not unique:
        return "no_older_context", None
    context = normalized(normalized(embeddings[list(unique.values())]).mean(axis=0))
    if not context.any():
        return "no_older_context", None

    observed = set(history)
    counts = Counter(row["item_id"])
    candidates = sorted(
        (item, index)
        for item, index, cat in zip(
            row["item_id"], row["item_id__embedding_idx"], row["category_id"]
        )
        if cat == categories[0]
        and item > 0
        and item not in observed
        and counts[item] == 1
        and index >= 0
    )
    if not candidates:
        return "no_same_category_decoy", None
    ids, indices = np.array(candidates).T
    decoys = normalized(embeddings[indices])
    valid = decoys.any(1)
    ids, decoys = ids[valid], decoys[valid]
    if not len(ids):
        return "no_same_category_decoy", None

    user = normalized(row["user_embedding"])
    scores = decoys @ user
    user_target = target @ user
    rng = np.random.default_rng(np.random.SeedSequence([SEED, row["feed_id"]]))
    choices = [
        rng.integers(len(ids)),
        np.argmax(scores),
        np.argmin(np.abs(scores - user_target)),
    ]
    directions = target - decoys[choices]
    return "eligible", dict(
        feed=row["feed_id"],
        pool=len(ids),
        context=len(unique),
        decoy_ids=ids[choices],
        history_margin=directions @ context,
        user_margin=directions @ user,
    )


def try_stats(margins):
    margins = np.asarray(margins)
    # Floating-point noise on mathematically identical cosine values is a tie.
    win, tie = int((margins > 1e-12).sum()), int((np.abs(margins) <= 1e-12).sum())
    n = len(margins)
    out = dict(
        count=n,
        wins=win,
        ties=tie,
        accuracy=(win + 0.5 * tie) / n if n else None,
        mean_margin=float(margins.mean()) if n else None,
    )
    if n > tie:
        test = binomtest(win, n - tie)
        ci = test.proportion_ci(0.95, method="wilson")
        out["ci95_nonties"] = [ci.low, ci.high]
        out["p_two_sided_nonties"] = test.pvalue
    return out


def summarize(records):
    result = {"feeds": len(records)}
    for j, name in enumerate(RULES):
        result[name] = {}
        for key, subset in (
            ("all", records),
            ("pool_at_least_two", [r for r in records if r["pool"] >= 2]),
            ("full_eight_context", [r for r in records if r["context"] == 8]),
        ):
            result[name][key] = {
                k: try_stats([r[k][j] for r in subset])
                for k in ("history_margin", "user_margin")
            }
    result["context_length_median"] = float(np.median([r["context"] for r in records]))
    result["pool_q10_median_q90"] = np.quantile(
        [r["pool"] for r in records], [0.1, 0.5, 0.9]
    ).tolist()
    return result


def freeze(root, mmap_path, condition):
    df = read_split(root, FIELDS, condition).sort(["timestamp", "feed_id"])
    mm = np.memmap(mmap_path, dtype="int8", mode="r").reshape(-1, 128)
    users = set()
    known, anonymous = [], []
    counts = Counter()
    group_counts = {"known": Counter(), "anonymous": Counter()}
    for row in df.iter_rows(named=True):
        group = "known" if row["user_id"] > 0 else "anonymous"
        skip, result = compare_feed(row, mm)
        counts[skip] += 1
        group_counts[group][skip] += 1
        if result is None:
            continue
        if group == "known":
            if row["user_id"] in users:
                continue
            users.add(row["user_id"])
            known.append(result)
        else:
            anonymous.append(result)
    known_feeds = int((df["user_id"] > 0).sum())
    detail = {
        "screened_feeds": len(df),
        "known_feeds": known_feeds,
        "anonymous_feeds": len(df) - known_feeds,
        "screened_known_distinct_users": df.filter(pl.col("user_id") > 0)[
            "user_id"
        ].n_unique(),
        "exclusive_screening_counts": dict(counts),
        "screening_by_group": {k: dict(v) for k, v in group_counts.items()},
        "all_feed_eligibility": counts["eligible"] / len(df),
        "known": summarize(known),
        "anonymous": summarize(anonymous),
    }
    return detail, known, anonymous


def label_audit(root, condition, frozen):
    """Labels are joined to already selected IDs, never passed to freeze()."""
    ids = [r["feed"] for r in frozen]
    labels = read_split(root, ["feed_id", "item_id", "target"], condition).filter(
        pl.col("feed_id").is_in(ids)
    )
    selected = {r["feed"]: r["decoy_ids"] for r in frozen}
    hits = []
    for feed, items, target in labels.iter_rows():
        label = dict(zip(items, target))
        hits.append([label[item] for item in selected[feed]])
    assert len(hits) == len(frozen)
    array = np.asarray(hits)
    return {
        name: {
            "count": len(hits),
            "positives": int(array[:, i].sum()),
            "positive_fraction": float(array[:, i].mean()),
        }
        for i, name in enumerate(RULES)
    }


def main():
    train = Path("/tmp/avito-ml-cup-2026/neural-raw/train")
    val = Path("/tmp/avito-model-plan/real_val")
    inputs = [
        (
            "production",
            train,
            train / "item_embeddings/data.memmap",
            pl.col("feed_id") % 8 == 0,
        ),
        ("late", val, val / "data.memmap", pl.col("timestamp") > 1790233728),
    ]
    frozen = [freeze(root, mm, condition) for _, root, mm, condition in inputs]
    result = {}
    for (name, root, _, condition), (detail, known, anonymous) in zip(inputs, frozen):
        detail["posthoc_label_audit_known"] = label_audit(root, condition, known)
        detail["posthoc_label_audit_anonymous"] = label_audit(
            root, condition, anonymous
        )
        result[name] = detail
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

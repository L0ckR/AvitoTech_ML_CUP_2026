"""Within-category history subspace compatibility with an aligned real-axis placebo."""

import argparse
import json
import sys
from collections import defaultdict
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "retrieval"))
from measure import (
    FIT_END,
    R02,
    TUNE_END,
    VAL,
    fit_logit,
    load_scores,
    load_vectors,
    ordinal,
    paired_statistics,
    per_feed_ndcg,
)
from quantize import unit

KEYS = ["feed_id", "item_id"]
CAND = ["item_id", "item_id__embedding_idx", "category_id", "target"]
HIST = ["history__item_id", "history__item_id__embedding_idx", "history__category_id"]
WIDTH = 64
RANK = 3
MIN_HISTORY = 5


class CategoryProfile(NamedTuple):
    stratum: tuple[int, int, int]
    user: int
    feed: int
    time: int
    center: np.ndarray
    axes: np.ndarray
    spectrum: np.ndarray
    variance_explained: float
    rows: np.ndarray
    candidate_indices: np.ndarray


def geometry(history, weight):
    mean = weight @ history
    length = np.linalg.norm(mean)
    if length < 1e-5:
        return None
    center = mean / length
    shifted = history - (history @ center)[:, None] * center
    data = np.sqrt(weight / weight.sum())[:, None] * shifted
    gram = data @ data.T
    eigenvalues, coordinates = np.linalg.eigh(gram)
    keep = eigenvalues[-RANK:]
    if keep[0] < 1e-6:
        return None
    axes = (coordinates[:, -RANK:].T @ data) / np.sqrt(keep)[:, None]
    ratio = float(keep.sum() / eigenvalues.clip(0).sum())
    return center, axes, keep / keep.sum(), ratio


def align_axes(axes, before, after):
    diff = before - after
    norm2 = float(diff @ diff)
    return axes if norm2 < 1e-10 else axes - (2 / norm2) * (axes @ diff)[:, None] * diff


def axis_score(candidate, center, directions, weights):
    projected = (candidate @ directions.T) ** 2
    room = (1 - (candidate @ center) ** 2).clip(0.02)
    return (projected @ weights) / room


def feature_set(root):
    feeds = (
        pl.scan_parquet(sorted((root / "impressions").glob("*.parquet")))
        .select(
            "feed_id",
            "user_id",
            "timestamp",
            *CAND,
            *(pl.col(k).list.head(WIDTH) for k in HIST),
        )
        .sort("feed_id")
        .collect()
    )
    vectors = load_vectors(root)
    rows = int(feeds["item_id"].list.len().sum())
    output = np.zeros((rows, 7), np.float32)
    groups = []
    offset = 0
    for feed_id, user, time, *raw_arrays in feeds.iter_rows():
        item, index, category, _target, h_item, h_index, h_category = map(
            np.asarray, raw_arrays
        )
        have = np.flatnonzero((h_item > 0) & (h_index >= 0))
        eligible = np.flatnonzero((item > 0) & (index >= 0))
        if len(have) >= MIN_HISTORY and len(eligible) >= 2:
            _, dedup = np.unique(h_item[have], return_index=True)
            have = np.sort(have[dedup])
            h = unit(vectors[h_index[have]])
            c = unit(vectors[index[eligible]])
            history_present = np.any(h != 0, axis=1)
            candidates_present = np.any(c != 0, axis=1)
            sim = h @ c.T
            for code in np.intersect1d(h_category[have], category[eligible]):
                h_rows = np.flatnonzero((h_category[have] == code) & history_present)
                c_rows = np.flatnonzero(
                    (category[eligible] == code) & candidates_present
                )
                if len(h_rows) < MIN_HISTORY or len(c_rows) < 2:
                    continue
                weight = np.exp2(-have[h_rows] / 12).astype(np.float32)
                profile = geometry(h[h_rows], weight)
                if profile is None:
                    continue
                center, axes, spectrum, ratio = profile
                key = (
                    int(code),
                    int(np.digitize(len(h_rows), [8, 16, 32])),
                    int(np.digitize(ratio, [0.50, 0.70, 0.85])),
                )
                dest = offset + eligible[c_rows]
                local = sim[np.ix_(h_rows, c_rows)]
                average = np.average(local, axis=0, weights=weight)
                variance = np.average((local - average) ** 2, axis=0, weights=weight)
                score = rankdata(
                    axis_score(c[c_rows], center, axes, spectrum), method="average"
                ) / len(c_rows)
                output[dest, 1:5] = np.column_stack(
                    (local.max(0), average, variance, score)
                )
                along = c[c_rows] @ center
                tangent = local - (h[h_rows] @ center)[:, None] * along
                full = np.average(tangent**2, axis=0, weights=weight) / (
                    1 - along**2
                ).clip(0.02)
                output[dest, 6] = rankdata(full, method="average") / len(c_rows)
                groups.append(
                    CategoryProfile(
                        key,
                        user,
                        feed_id,
                        time,
                        center,
                        axes,
                        spectrum,
                        ratio,
                        dest,
                        index[eligible[c_rows]],
                    )
                )
        offset += len(item)
    if offset != len(output):
        raise ValueError("Candidate row offsets changed")
    banks = defaultdict(list)
    for profile in groups:
        if profile.time <= FIT_END:
            banks[profile.stratum].append(profile)
    rng = np.random.default_rng(929)
    covered = 0
    diff = 0
    for profile in groups:
        pool = banks[profile.stratum]
        other = None
        if pool:
            start = int(rng.integers(len(pool)))
            for move in range(len(pool)):
                proposal = pool[(start + move) % len(pool)]
                if proposal.feed != profile.feed and (
                    profile.user <= 0 or proposal.user != profile.user
                ):
                    other = proposal
                    break
        if other is None:
            continue
        rotated = align_axes(other.axes, other.center, profile.center)
        fake = rankdata(
            axis_score(
                unit(vectors[profile.candidate_indices]),
                profile.center,
                rotated,
                profile.spectrum,
            ),
            method="average",
        ) / len(profile.candidate_indices)
        output[profile.rows, 0] = 1
        output[profile.rows, 5] = fake
        covered += 1
        diff += int(not np.allclose(output[profile.rows, 4], fake))
    names = (
        "active",
        "maximum",
        "average",
        "variance",
        "real",
        "placebo",
        "full_tangent",
    )
    raw = feeds.select(
        "feed_id", "user_id", "timestamp", "item_id", "category_id", "target"
    ).explode("item_id", "category_id", "target")
    return raw.with_columns(
        [pl.Series(k, output[:, i]) for i, k in enumerate(names)]
    ).sort(KEYS), {
        "raw_valid_groups": len(groups),
        "matched_groups": covered,
        "real_vs_placebo_changed_groups": diff,
        "top3_variance_ratio_quantiles": np.quantile(
            [g.variance_explained for g in groups], [0.1, 0.5, 0.9]
        ).tolist(),
    }


def preserve_slots(frame, base, scores):
    category = frame["category_id"].to_numpy()
    feeds = frame["feed_id"].to_numpy()
    active = frame["active"].to_numpy() > 0
    key = 100 * feeds.astype(np.int64) + category
    ix = np.flatnonzero(active)
    order = np.lexsort((base[ix], key[ix]))
    ix = ix[order]
    boundaries = np.r_[0, np.flatnonzero(key[ix][1:] != key[ix][:-1]) + 1, len(ix)]
    out = base.copy()
    for left, right in pairwise(boundaries):
        select = ix[left:right]
        new_order = np.lexsort((base[select], scores[select]))
        out[select[new_order]] = base[select]
    return out


def evaluate(frame):
    feed, item, y, timestamp, user = (
        frame[k].to_numpy() for k in (*KEYS, "target", "timestamp", "user_id")
    )
    fit = timestamp <= FIT_END
    original = load_scores(frame.filter(pl.Series(fit)), True)
    new = pl.read_parquet(R02 / "ensemble-validation.parquet").sort(KEYS)
    val = frame.filter(pl.Series(~fit))
    if not new.select(*KEYS, "target").equals(val.select(*KEYS, "target")):
        raise ValueError("wrong r02 candidates")
    old = np.column_stack([ordinal(feed[fit], item[fit], x) for x in original.T]).mean(
        1
    )
    _, fit_sizes = np.unique(feed[fit], return_counts=True)
    _, starts, sizes = np.unique(feed[~fit], return_counts=True, return_index=True)
    base = 4 * new["score"].to_numpy() / np.repeat(sizes, sizes)
    q = np.empty(len(feed), dtype=np.float32)
    q[fit] = 4 * old / np.repeat(fit_sizes, fit_sizes)
    q[~fit] = base
    selected = np.flatnonzero(fit & (frame["active"].to_numpy() > 0))
    group = 100 * feed.astype(np.int64) + frame["category_id"].to_numpy()
    selected = selected[np.argsort(group[selected], kind="stable")]
    _, s0, n0 = np.unique(group[selected], return_index=True, return_counts=True)
    if not len(selected):
        raise ValueError("No supported conditional comparisons")
    ref = new["score"].to_numpy()
    ranks = {"r02": ref}
    coefs = {}
    variants = {
        "control": ("maximum", "average", "variance"),
        "real": ("maximum", "average", "variance", "real"),
        "placebo": ("maximum", "average", "variance", "placebo"),
    }
    for name, features in variants.items():
        dense = frame.select(features).to_numpy()
        sd = dense[selected].std(0).clip(0.05)
        x = np.column_stack((q, dense / sd)).astype(np.float32)
        w = fit_logit(x[selected], s0, n0, y[selected])
        coefs[name] = w.tolist()
        if w[0] <= 0:
            raise ValueError("Rank base slope must stay positive")
        ranks[name] = preserve_slots(val, ref, x[~fit] @ w)
    for name, col in (
        ("raw_real", "real"),
        ("raw_placebo", "placebo"),
        ("raw_full_tangent", "full_tangent"),
        ("raw_maximum", "maximum"),
        ("raw_average", "average"),
        ("restricted_oracle", "target"),
    ):
        ranks[name] = preserve_slots(val, ref, val[col].to_numpy())
    ndcg = {
        k: per_feed_ndcg(feed[~fit], y[~fit], score)[1] for k, score in ranks.items()
    }
    cut = timestamp[~fit][starts] <= TUNE_END
    cluster = np.where(
        user[~fit][starts] > 0,
        user[~fit][starts],
        -feed[~fit][starts].astype(np.int64) - 1,
    )
    valid = val["active"].to_numpy() > 0
    out = {
        "fit_active_rows": len(selected),
        "fit_active_groups": len(s0),
        "coefs": coefs,
        "cuts": {},
    }
    for name, mask in ("early", cut), ("late", ~cut):
        rows = np.repeat(mask, sizes)
        active = rows & valid
        out["cuts"][name] = {
            "feeds": int(mask.sum()),
            "active_feeds": int(np.unique(feed[~fit][active]).size),
            "rows": int(rows.sum()),
            "active_rows": int(active.sum()),
            "active_positives": int(y[~fit][active].sum()),
            "ndcg": {k: float(v[mask].mean()) for k, v in ndcg.items()},
            "comparison": {
                f"{a}_vs_{b}": paired_statistics(
                    (ndcg[a] - ndcg[b])[mask], cluster[mask]
                )
                for a, b in (
                    ("real", "placebo"),
                    ("real", "control"),
                    ("real", "r02"),
                    ("raw_real", "raw_placebo"),
                    ("raw_real", "raw_full_tangent"),
                    ("raw_real", "raw_maximum"),
                    ("raw_real", "raw_average"),
                )
            },
            "restricted_oracle_gain": float(
                (ndcg["restricted_oracle"] - ndcg["r02"])[mask].mean()
            ),
            "candidate_proposal_oracle_gain": float(
                np.maximum(ndcg["real"] - ndcg["control"], 0)[mask].mean()
            ),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frame, diagnostic = feature_set(VAL)
    print(json.dumps(diagnostic), flush=True)
    result = evaluate(frame)
    result["structures"] = diagnostic
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: v["ndcg"] for key, v in result["cuts"].items()}), flush=True)


if __name__ == "__main__":
    main()

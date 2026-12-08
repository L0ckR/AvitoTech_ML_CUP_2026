"""Compare deep positives to exposed candidates in the same feed and rank band."""

import json
from pathlib import Path
import sys

import numpy as np
import polars as pl
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from experiments.target_039.audience_item_response.calibrate import checked_keys, load as load_ranks
from experiments.target_039.learner.fit import KEYS, FIT_END, PREPARED, TUNE_END
from experiments.target_039.new_signal.positive_regimes import CONTEXT


def load():
    src = pl.scan_parquet(sorted((PREPARED / "val").glob("*.parquet")))
    features = ["timestamp", "user_id", "target", "feed_size", "category_id", "feed_category_count",
                "embedding_cosine_feed_rank", "history_category_id_count", "history_category_id_recency",
                *[f"f{k}" for k in range(1, 6)], *[f"f{k}_feed_rank" for k in range(1, 6)]]
    dense_features = ["history_length", "nearest_history_position", "slate_cos_support_85",
                      "history_32_max", "history_256_max", "slate_same_category_max"]
    data = checked_keys(src.select(*KEYS, *features).collect())
    dense = checked_keys(pl.read_parquet(sorted(CONTEXT.glob("*.parquet")), columns=[*KEYS, *dense_features]))
    if not data.select(KEYS).equals(dense.select(KEYS)):
        raise ValueError("Mismatched prepared and contextual candidate keys")
    fit, held = load_ranks()
    ranks = pl.concat([part.select(*KEYS, "r02") for part in (fit, held)])
    data = data.hstack(dense.select(dense_features)).join(ranks, on=KEYS, validate="1:1").sort(KEYS)
    if data.height != fit.height + held.height:
        raise ValueError("Missing candidate ranks")
    return data


def masks(f):
    a = {k: f[k].to_numpy() for k in f.columns}
    size, same, count = (a[k] for k in ("feed_size", "feed_category_count", "history_category_id_count"))
    share = same / size
    history_share = count / np.maximum(a["history_length"], 1)
    affinity = a["embedding_cosine_feed_rank"]
    group = {
        "category_singleton_in_feed": same == 1,
        "category_at_most_10pct_of_feed": share <= .1,
        "category_at_least_half_of_feed": share >= .5,
        "category_absent_from_history": count == 0,
        "category_at_least_half_of_history": history_share >= .5,
        "rare_in_feed_common_in_history": (share <= .2) & (history_share >= .2),
        "common_in_feed_rare_in_history": (share >= .2) & (history_share <= .025),
        "category_in_last_3_history": a["history_category_id_recency"] >= 1/3,
        "cosine_user_top_quintile": affinity >= .8,
        "cosine_user_bottom_quintile": affinity <= .2,
        "semantic_neighbor_in_feed_085": a["slate_cos_support_85"] > 0,
        "semantic_neighbor_in_last_32_085": a["history_32_max"] >= .85,
        "semantic_neighbor_only_beyond_32_085": (a["history_32_max"] < .85) & (a["history_256_max"] >= .85),
        "cosine_user_bottom_half_close_history": (affinity <= .5) & (a["history_256_max"] >= .85),
    }
    for k in range(1, 6):
        v, order = a[f"f{k}"], a[f"f{k}_feed_rank"]
        group.update({f"f{k}_zero": v == 0, f"f{k}_top_quintile": order >= .8,
                      f"f{k}_bottom_quintile": order <= .2})
    for c in np.unique(a["category_id"]):
        group[f"category_{c}"] = a["category_id"] == c
    return group


def prep(f):
    fid = f["feed_id"].to_numpy()
    _, starts, sizes = np.unique(fid, return_index=True, return_counts=True)
    y = f["target"].to_numpy().astype(bool)
    rank = f["r02"].to_numpy()
    pos = f["feed_size"].to_numpy() + 1 - rank
    deep = pos > 10
    group = np.repeat(np.arange(len(starts)), sizes)
    uid = f["user_id"].to_numpy()[starts]
    users = np.unique(np.where(uid > 0, uid, -fid[starts].astype(np.int64) - 1), return_inverse=True)[1]
    # Five-position bands preserve exact feed context and avoid attributing its total propensity to an item.
    band, inverse = np.unique(np.stack((group, ((pos - 1) // 5).astype(int)), axis=1), axis=0, return_inverse=True)
    counts = np.bincount(inverse)
    n_positive = np.bincount(inverse, weights=y)
    discount = 1 / np.log2(2 + np.arange(max(sizes)))
    per_feed_idcg = np.r_[0, discount.cumsum()][np.add.reduceat(y.astype(int), starts)]
    return dict(f=f, starts=starts, sizes=sizes, users=users, band_to_feed=band[:, 0],
                inverse=inverse, counts=counts, n_positive=n_positive, pos=pos, y=y, deep=deep,
                probability=(n_positive / counts)[inverse], discount=discount, idcg=per_feed_idcg, group=group)


def summarize(m, d):
    deep, y = d["deep"], d["y"]
    subset = m & deep
    per_feed_labels = np.add.reduceat((subset & y).astype(int), d["starts"])
    expected = np.add.reduceat(subset * d["probability"], d["starts"])
    diff = per_feed_labels - expected
    cluster = np.bincount(d["users"], weights=diff)
    cluster_n = np.bincount(d["users"])
    se_total = np.sqrt(((cluster - np.mean(diff) * cluster_n)**2).sum() * len(cluster) / (len(cluster) - 1))
    z = diff.sum() / max(se_total, 1e-6)
    return {"deep_candidates": int(subset.sum()), "all_segment_positives": int((m & y).sum()),
            "deep_positives": int(per_feed_labels.sum()), "expected_deep_positives": float(expected.sum()),
            "excess": float(diff.sum()), "cluster_se": float(se_total), "z": float(z),
            "two_sided_p": float(2 * norm.sf(abs(z))), "affected_feeds": int((per_feed_labels > 0).sum())}


def oracle(m, d):
    marked = m & d["y"] & d["deep"]
    order = np.lexsort((d["pos"], d["group"]))
    mark = marked[order]
    # A stable move of each marked positive to the front of its own feed.
    old = d["pos"][order].astype(int)
    group = d["group"][order]
    cumulative = np.cumsum(mark, dtype=int)
    offset = np.r_[0, cumulative[:-1]][d["starts"]]
    preceding = cumulative - offset[group]
    moved = np.add.reduceat(mark.astype(int), d["starts"])
    pos = np.where(mark, preceding, old - preceding + moved[group])
    delta = (d["discount"][pos - 1] - d["discount"][old - 1]) * d["y"][order]
    return float(np.mean(np.add.reduceat(delta, d["starts"]) / d["idcg"]))


def oracle_within_slots(mask, d):
    group, pos = d["group"][mask], d["pos"][mask].astype(int)
    labels = d["y"][mask]
    original = np.lexsort((pos, group))
    ideal = np.lexsort((pos, -labels.astype(int), group))
    old_group = group[original]
    if not np.array_equal(old_group, group[ideal]):
        raise ValueError("Oracle transferred a positive between feeds")
    gain = d["discount"][pos[original] - 1] * (labels[ideal].astype(float) - labels[original])
    return float((gain / d["idcg"][old_group]).sum() / len(d["starts"]))


def main():
    frame = load()
    samples = {"fit": frame.filter(pl.col("timestamp") <= FIT_END),
               "early": frame.filter((pl.col("timestamp") > FIT_END) & (pl.col("timestamp") <= TUNE_END)),
               "late": frame.filter(pl.col("timestamp") > TUNE_END)}
    out = {}
    shortlist = []
    for w, f in samples.items():
        d = prep(f)
        segments = masks(f)
        reports = {name: summarize(m, d) for name, m in segments.items()}
        if w == "fit":
            # Broad exposure and a non-negligible positive count are required for a useful large-scale policy.
            eligible = [k for k,r in reports.items() if r["deep_positives"] >= 100 and r["deep_candidates"] >= 1000]
            shortlist = sorted(eligible, key=lambda k: -reports[k]["excess"])[:8]
        ntests = len(segments)
        for k in reports:
            reports[k]["bonferroni_p"] = min(1., reports[k]["two_sided_p"] * ntests)
        for k in shortlist:
            reports[k]["oracle_promote_deep_segment_positives_delta_ndcg"] = oracle(segments[k], d)
            reports[k]["oracle_sort_within_all_segment_slots_delta_ndcg"] = oracle_within_slots(segments[k], d)
            reports[k]["oracle_sort_within_deep_segment_slots_delta_ndcg"] = oracle_within_slots(segments[k] & d["deep"], d)
        out[w] = {"feeds": len(d["starts"]), "candidates": len(f), "positives": int(d["y"].sum()),
                  "deep_positives": int((d["deep"] & d["y"]).sum()), "deep_candidates": int(d["deep"].sum()),
                  "segments": reports}
        print(w,[(k,round(reports[k]["excess"],1),round(reports[k]["z"],1)) for k in shortlist], flush=True)
    packet = {"depth": "rank > 10", "comparison": "candidate share times actual positives in the same feed and five-position rank band",
              "selection": "top eight by excess number of deep positives on fit, >=100 deep positives and >=1000 deep exposures",
              "oracle": "stable move to the front of deep positives in the specified segment, using validation labels; unattainable reference",
              "waves": out, "fit_shortlist": shortlist}
    (HERE / "audit.json").write_text(json.dumps(packet, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

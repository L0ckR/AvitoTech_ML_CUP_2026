"""Screen prefix matching against coarse and suffix-only SID controls on official NDCG."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import rankdata

from quantize import HERE, encode, load_vectors

ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "experiments/neural_fulltrain_20261117"), str(ROOT / "experiments/neural_hypotheses_20261117")]
from compare import checked_scores, ordinal, per_feed_ndcg
from joint_analysis import paired_statistics


def main():
    val = Path("/tmp/avito-model-plan/real_val")
    base = checked_scores(ROOT / "solution/history-neural-fulltrain-r02/ensemble-validation.parquet", labels=True)
    per = pl.read_parquet(ROOT / "experiments/neural_fulltrain_20261117/comparison-r02/per_feed.parquet").sort("feed_id")
    with np.load(HERE / "codebooks.npz") as z:
        books = z["first"], z["second"]
    code = encode(load_vectors(val), books)
    code = np.vstack([code, [-1, -1]])
    rows = (pl.scan_parquet(sorted((val / "impressions").glob("*.parquet"))).filter(pl.col("timestamp") > 1790110848)
            .select("feed_id","item_id","item_id__embedding_idx","history__item_id","history__item_id__embedding_idx")
            .sort("feed_id").collect())
    variants = ["prefix", "coarse", "suffix"]
    shifted = {v: np.zeros(len(base)) for v in variants}
    counts = np.zeros((len(base), 3), np.int16)
    available = np.zeros(len(base), bool)
    start = 0
    feeds, items, labels, scores = (base[c].to_numpy() for c in ("feed_id", "item_id", "target","score"))
    for feed, item, idx, history_ids, history_idx in rows.iter_rows():
        ix = np.argsort(item)
        n = len(ix)
        span = slice(start, start+n)
        if np.any(feeds[span] != feed) or not np.array_equal(np.asarray(item)[ix], items[span]):
            raise ValueError("Validation keys differ")
        c = code[np.asarray(idx)[ix]]
        distinct = {}
        for k, j in zip(history_ids[:32], history_idx[:32]):
            if k > 0 and j >= 0 and code[j, 0] >= 0:
                distinct.setdefault(k, j)
        old = code[np.fromiter(distinct.values(), dtype=np.int64)]
        covered = (c[:, 0] >= 0) & (len(old) > 0)
        available[span] = covered
        left = c[:,0,None] == old[:,0]
        right = c[:,1,None] == old[:,1]
        for k,(name,mask) in enumerate(zip(variants,[left & right, left, right])):
            count = mask.sum(axis=1)
            counts[span,k] = count
            adjusted = scores[span].astype(float) / n
            if covered.any():
                ranks = rankdata(count[covered]) - (covered.sum() + 1) / 2
                adjusted[covered] += .05 * ranks / covered.sum()
            # Lexicographic secondary key uses the pre-existing ensemble order.
            order = np.lexsort((-scores[span], -np.round(adjusted, 12)))
            shifted[name][start + order] = np.arange(n, 0, -1)
        start += n
    if start != len(base):
        raise ValueError("Validation coverage changed")
    ids, baseline = per_feed_ndcg(feeds, labels, scores)
    np.testing.assert_array_equal(ids, per["feed_id"])
    np.testing.assert_allclose(baseline, per["full_three_seed_ensemble"], rtol=0, atol=1e-12)
    values = {n:per_feed_ndcg(feeds,labels,s)[1] for n,s in shifted.items()}
    stats = {}
    pvals = []
    for split, mask in [("tuning",per["tuning"].to_numpy()),("late",~per["tuning"].to_numpy())]:
        rowmask = np.isin(feeds,ids[mask])
        record = {"feeds":int(mask.sum()),"rows":int(rowmask.sum()),"valid_candidate_and_history":float(available[rowmask].mean()),
                  "baseline_ndcg":float(baseline[mask].mean()), "comparisons":{}, "history_match_coverage":{}}
        for i,k in enumerate(variants):
            record["history_match_coverage"][k] = {"candidates":float((counts[rowmask,i]>0).mean()),
                                                    "positives":float((counts[rowmask & (labels==1),i]>0).mean())}
        for name, other in [("r02",baseline),("coarse",values["coarse"]),("suffix",values["suffix"])]:
            delta = values["prefix"][mask] - other[mask]
            r = paired_statistics(delta,per["user_cluster"].to_numpy()[mask])
            record["comparisons"][name] = r
            pvals.append(r["p_signflip_two_sided"] if r["delta_ndcg"] > 0 else 1.)
        record["ndcg"] = {k:float(v[mask].mean()) for k,v in values.items()}
        stats[split] = record
    present = code[:-1][code[:-1,0] >= 0]
    out = {"book_sha256":hashlib.sha256((HERE/"codebooks.npz").read_bytes()).hexdigest(),
           "occupied_prefixes_in_validation_table":len(np.unique(present[:,0]*64+present[:,1])),
           "replicability_positive_p":max(pvals),"splits":stats}
    (HERE/"history-results.json").write_text(json.dumps(out,indent=2)+"\n")
    print({s:stats[s]["comparisons"]["r02"] for s in stats})


if __name__ == "__main__":
    main()

"""Reconstruct signed pair cues from a small deterministic sample of original snapshots."""
import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import digest
from experiments.target_039.group_error_budget.inputs import DEFAULT as GROUPS
from experiments.target_039.intent_switch.teacher import BOOK, TRAIN, VAL
from research.semantic_ids_20261118.quantize import load_vectors

WORK = Path("/tmp/avito-personal-group-choice")
HERE = Path(__file__).resolve().parent


def unit(rows):
    rows = np.asarray(rows, dtype=float)
    norms = np.linalg.norm(rows, axis=-1, keepdims=True)
    return rows / np.where(norms == 0., 1., norms)


def raw_signals(history, head_x, head_cat, group_a, group_b, vectors, centers):
    seen = set()
    events = []
    for index, (item, vector, cat, typ) in enumerate(zip(*[history["history__"+c][:64] for c in
            ("item_id","item_id__embedding_idx","category_id","event_type")],strict=True)):
        if item <= 0 or vector < 0 or cat < 0 or cat >= 54 or item in seen:
            continue
        v = unit(vectors[vector])
        if not v.any():
            continue
        seen.add(item)
        node = 64*cat + np.argmin(((centers-v)**2).sum(axis=1))
        events.append((index, cat, typ, node, *(head_x @ v)))
    if not events:
        return np.zeros(6)
    idx, cat, typ, node, a, b = np.asarray(events).T
    diff = a-b
    w8 = np.exp2(-idx/8.)
    w4 = np.exp2(-idx/4.)
    valid = idx<16
    intense = typ>1
    return np.array([diff[0],a[valid].max()-b[valid].max() if valid.any() else 0.,
                     w8 @ ((node==group_a).astype(float)-(node==group_b)) / w8.sum(),
                     w8 @ ((cat==head_cat[0]).astype(float)-(cat==head_cat[1])) / w8.sum(),
                     w4 @ np.sign(diff) / w4.sum(),
                     w8[intense] @ diff[intense] / w8[intense].sum() if intense.any() else 0.])


def audit(split):
    path = WORK / (split+".parquet")
    pair = pl.read_parquet(path)
    if split=="production":
        source = pl.read_parquet(GROUPS.parent/"production_duels.parquet")
        sorted_pair = source.select(pl.col("feed_id").cast(pl.Int64),pl.min_horizontal("node","other_node").alias("group_a"),
                                    pl.max_horizontal("node","other_node").alias("group_b"),
                                    pl.when(pl.col("node")<pl.col("other_node")).then(pl.col("target")).otherwise(
                                        1-pl.col("target")).alias("target_a")).sort("feed_id","group_a","group_b")
        if not pair.select(sorted_pair.columns).sort("feed_id","group_a","group_b").equals(sorted_pair):
            raise ValueError("Production real choices do not match source")
    elif "target_a" in pair.columns:
        raise ValueError("Unexpected randomized label in model inputs")
    donor = pair.select("feed_id","user_id","timestamp","donor_feed_id","donor_user_id","donor_timestamp").unique()
    if donor.height!=pair["feed_id"].n_unique():
        raise ValueError("A feed has more than one history donor")
    valid = donor.filter(pl.col("donor_feed_id")>=0)
    if valid.filter((pl.col("user_id")==pl.col("donor_user_id")) |
                    (pl.col("donor_timestamp")>=pl.col("timestamp"))).height:
        raise ValueError("Future or same user in placebo")
    anchors = (pair.filter(pl.col("donor_feed_id")>=0).group_by("feed_id").first().sort("feed_id"))
    sample = anchors[np.linspace(0,len(anchors)-1,31,dtype=int)]
    ids = np.unique(np.r_[sample["feed_id"].to_numpy(),sample["donor_feed_id"].to_numpy()])
    root = TRAIN if split=="production" else VAL
    cols = ["feed_id","item_id","item_id__embedding_idx","category_id",
            *["history__"+k for k in ["item_id","item_id__embedding_idx","category_id","event_type"]]]
    subset = (pl.scan_parquet(str(root/"impressions/*.parquet"))
              .filter(pl.col("feed_id").is_in(pl.Series(ids).cast(pl.Int32).implode())).select(cols).collect())
    by_id = {r["feed_id"]:r for r in subset.iter_rows(named=True)}
    centers = np.load(BOOK)["first"].astype(float)
    vectors = load_vectors(root)
    largest_error = 0.
    checked = 0
    for row in sample.iter_rows(named=True):
        f = by_id[row["feed_id"]]
        head = [f["item_id"].index(row["item_"+s]) for s in ["a","b"]]
        vec = [f["item_id__embedding_idx"][i] for i in head]
        x = np.array([unit(vectors[i]) if i>=0 else np.zeros(128) for i in vec])
        cat = [f["category_id"][i] for i in head]
        for name,hr in [("own",f),("swap",by_id[row["donor_feed_id"]])]:
            actual = raw_signals(hr,x,cat,row["group_a"],row["group_b"],vectors,centers)
            expected = np.array([row[name+"_"+col] for col in
                                 ["last_cos","max16","node_half8","cat_half8","win_half4","type_gt1_cos_half8"]])
            np.testing.assert_allclose(actual,expected,rtol=0,atol=3e-6)
            largest_error = max(largest_error,float(np.abs(actual-expected).max()))
            checked += 1
    return {"pairs":len(pair),"source_hash":digest(path),"verified_recipient_feeds":donor.height,
            "sampled_raw_histories":checked,"max_feature_difference":largest_error,
            "source_choices_verified":split=="production"}


if __name__=="__main__":
    report = {name:audit(name) for name in ["production","randomized"]}
    (HERE/"input_audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)

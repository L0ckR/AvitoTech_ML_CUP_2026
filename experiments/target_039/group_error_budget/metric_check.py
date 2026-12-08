"""Evaluate a frozen full-list ranking on prespecified alternative metrics and UTC days."""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import digest, ordinal, paired_bootstrap
from experiments.target_039.intent_switch.evaluate import DEFAULT, KEYS, load_reference, read_predictions
from experiments.target_039.intent_switch.teacher import VAL

HERE = Path(__file__).resolve().parent


def metrics(rank, target, starts):
    if not np.issubdtype(rank.dtype,np.integer) or rank.min() != 1:
        raise ValueError("1-based integer positions required")
    positive = np.add.reduceat(target.astype(int), starts)
    if positive.min() < 1:
        raise ValueError("Expected a positive in every complete held slate")
    discount = np.r_[0., 1/np.log2(2+np.arange(rank.max()))]
    ideal = discount.cumsum()
    gain = target * discount[rank]
    values = {"full_ndcg":np.add.reduceat(gain,starts)/ideal[positive]}
    for k in (5,10):
        values[f"ndcg_at_{k}"] = np.add.reduceat(gain*(rank<=k),starts)/ideal[np.minimum(positive,k)]
    values["recall_at_10"] = np.add.reduceat((rank<=10)*target,starts,dtype=int)/positive
    values["mrr"] = 1./np.minimum.reduceat(np.where(target==1,rank,rank.max()+1),starts)
    values["hit_at_1"] = np.add.reduceat((rank==1)*target,starts,dtype=int)
    return values


def date_utc(ts):
    return datetime.fromtimestamp(int(ts),timezone.utc).isoformat()


def main():
    previous = json.loads((HERE.parent/"intent_switch/results.json").read_text())
    if digest(DEFAULT) != previous["sha256"]["predictions"]:
        raise ValueError("Expected frozen history-transition predictions")
    frame = read_predictions(DEFAULT)
    ref, meta, base_order, saved_full, _, hashes = load_reference()
    if not frame.select(KEYS).equals(ref.select(KEYS)):
        raise ValueError("Different candidate keys")
    feed, item, targets = (ref[k].to_numpy() for k in (*KEYS,"target"))
    f, starts, sizes = np.unique(feed,return_index=True,return_counts=True)
    np.testing.assert_array_equal(f,meta["feed_id"])
    baseline = frame["r02_rank"].to_numpy()
    end = 1+np.repeat(sizes,sizes)
    np.testing.assert_array_equal(end-base_order.astype(int),baseline)
    challenger = end-ordinal(feed,item,frame["signal"].to_numpy()).astype(int)
    base, signal = (metrics(x,targets,starts) for x in (baseline,challenger))
    np.testing.assert_allclose(base["full_ndcg"],saved_full,rtol=0,atol=1e-12)
    raw_meta = (pl.scan_parquet(str(VAL/"impressions/*.parquet")).select("feed_id","timestamp","user_id")
                .with_columns(pl.col("feed_id").cast(pl.Int64)).collect())
    slates = meta.select("feed_id","tuning","user_cluster").join(
        raw_meta,on="feed_id",how="left",validate="1:1",maintain_order="left")
    if slates.null_count().to_numpy().any():
        raise ValueError("Incomplete metadata")
    user = slates["user_cluster"].to_numpy()
    known = slates["user_id"].to_numpy() > 0
    np.testing.assert_array_equal(user,np.where(known,slates["user_id"].to_numpy(),-f-1))
    time = slates["timestamp"].to_numpy()
    early = slates["tuning"].to_numpy()
    waves = {}
    for w, choose in (("early",early),("late",~early)):
        clock, usr, present = time[choose], user[choose], known[choose]
        _, item_counts = np.unique(item[np.repeat(choose,sizes)],return_counts=True)
        row = {"feeds":int(choose.sum()),"user_clusters":len(np.unique(usr)),
               "distinct_items":len(item_counts),"fraction_of_rows_with_repeated_item":float(
                   item_counts[item_counts > 1].sum() / item_counts.sum()),
               "known_users":len(np.unique(usr[present])),"feeds_missing_user_id":int((~present).sum()),
               "utc_from":date_utc(clock.min()),"utc_to":date_utc(clock.max()),"scores":{}}
        for name in base:
            orig, model = base[name][choose],signal[name][choose]
            delta = model-orig
            delta[np.abs(delta)<1e-14] = 0.
            estimate = paired_bootstrap(delta, usr)
            row["scores"][name] = {"r02":float(orig.mean()),"signal":float(model.mean()),
                                   "delta":estimate["delta_ndcg"],"paired_ci95":estimate["ci95"],
                                   "improved":estimate["improved_feeds"], "degraded":estimate["degraded_feeds"],
                                   "nonzero_delta_feeds":int((delta!=0).sum())}
        previous_delta = previous["waves"][w]["contrasts"]["signal_vs_r02"]
        for key,prior in [("delta","delta_ndcg"),("paired_ci95","ci95")]:
            np.testing.assert_allclose(row["scores"]["full_ndcg"][key],previous_delta[prior],rtol=0,atol=1e-12)
        days = clock.astype("datetime64[s]").astype("datetime64[D]")
        dd = signal["full_ndcg"][choose]-base["full_ndcg"][choose]
        row["utc_days"] = {str(day):{"feeds":int((days==day).sum()),"full_ndcg_delta":float(dd[days==day].mean())}
                           for day in np.unique(days)}
        waves[w]=row
    report = {"predictions_sha256":digest(DEFAULT),"r02_sha256":hashes["r02"],
              "estimand":"Feed-macro differences on the same held labels. NDCG@k normalizes by IDCG@k; Recall@10 is hits at 10 / all feed positives. MRR uses the position of the first positive. Hit@1 is binary.",
              "uncertainty":"5000 paired user-cluster bootstrap replicates, fixed models, seed 20261117. Each missing user ID forms one feed cluster. Intervals are pointwise; do not cover training, selection or future-day variability.",
              "known_users_in_both_held_waves":len(np.intersect1d(user[known&early],user[known&~early])),
              "waves":waves}
    (HERE/"metric_check.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(waves,allow_nan=False))


if __name__=="__main__":
    main()

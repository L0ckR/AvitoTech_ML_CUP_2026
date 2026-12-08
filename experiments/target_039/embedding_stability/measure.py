"""Learn shared cross-split change directions, then test their use on all later candidates."""
import argparse
import json
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.target_039.new_signal.positive_regimes import (
    FIT_END, KEYS, R02, TUNE_END, design, load_frame, ordinal, per_feed_ndcg, score_frame,
)
from experiments.target_039.retrieval.measure import TRAIN, VAL, item_vectors, load_vectors, paired_statistics, unit
from experiments.target_039.strong_supervision.measure import objective

INDEX = "item_id__embedding_idx"
NUMERIC = [f"f{i}" for i in range(1, 6)]
DIMS = 16
SEED = 12551


def reading(frame):
    cols = ["item_id", INDEX, "target", "category_id", *NUMERIC]
    feeds = (pl.scan_parquet(sorted((VAL / "impressions").glob("*.parquet")))
             .select("feed_id", "user_id", "timestamp", "user_embedding", *cols).sort("feed_id").collect())
    flat = feeds.drop("user_embedding").explode(cols).sort(KEYS)
    key_labels = [*KEYS, "target"]
    if not flat.select(key_labels).equals(frame.select(key_labels)):
        raise ValueError("Candidate IDs and labels disagree with prepared validation")
    all_pos = feeds["user_id"].filter(feeds["user_id"]>0).unique()
    return feeds, flat, all_pos


def train_basis(raw, frame, users, manifest):
    paths = [Path(rec["path"]) for _, rec in sorted(json.loads(manifest.read_text()).items())]
    if len(paths) != 62 or len(set(p.resolve() for p in paths)) != 62:
        raise ValueError("Expected 62 verified production shards")
    items = (raw.filter((pl.col("item_id") > 0) & (pl.col(INDEX) >= 0))
             .select("feed_id", "timestamp", "user_id", "item_id", INDEX, "category_id")
             .sort("timestamp", "feed_id")
             .unique("item_id", keep="first", maintain_order=True))
    prior = (
        pl.scan_parquet(paths).select("timestamp", "user_id", "item_id", "category_id", INDEX)
        .filter(~pl.col("user_id").is_in(users.implode()))
        .explode("item_id", "category_id", INDEX)
        .filter((pl.col("item_id") > 0) & (pl.col(INDEX) >= 0))
        .join(items.select("item_id").lazy(), on="item_id", how="semi")
        .group_by("item_id").agg(pl.struct(INDEX, "category_id", "timestamp").sort_by("timestamp").last())
        .unnest(INDEX)
        .rename({INDEX: "old", "category_id": "old_category", "timestamp": "prior"})
        .collect()
    )
    if prior["prior"].max() >= raw["timestamp"].min():
        raise ValueError("A production donor crosses the randomized chronology")
    pairs = items.join(prior, on="item_id", how="inner").filter(pl.col("category_id") == pl.col("old_category")).sort("item_id")
    a = unit(load_vectors(TRAIN)[pairs["old"].to_numpy()].astype(np.float32))
    b = unit(load_vectors(VAL)[pairs[INDEX].to_numpy()].astype(np.float32))
    length = np.linalg.norm(b-a, axis=1)
    changes = (length >= .008) & (length <= .15) & a.any(1) & b.any(1)
    timestamp = pairs["timestamp"].to_numpy()
    later_users = (frame.filter((pl.col("timestamp") > FIT_END) & (pl.col("user_id") > 0))
                   .get_column("user_id").unique().to_numpy())
    past = (timestamp <= FIT_END) & ~np.isin(pairs["user_id"].to_numpy(), later_users)
    learn = past & changes
    covariance = a[past].astype(np.float64).T @ a[past].astype(np.float64) / past.sum()
    eig, axis = np.linalg.eigh(covariance)
    whiten = (axis / np.sqrt(eig + .12*eig.mean())).astype(np.float32)
    drift = unit((b[learn] - a[learn]) @ whiten).astype(np.float64)
    values, directions = np.linalg.eigh(drift.T @ drift / len(drift))
    real = directions[:, -DIMS:].astype(np.float32)
    sign = np.random.default_rng(SEED).choice(np.array([-1, 1], np.float32), len(real))
    placebo = real * sign[:, None]
    np.testing.assert_allclose(np.diag(real @ real.T), np.diag(placebo @ placebo.T), atol=1e-7)
    outcome = {"prior_donors": prior.height, "matched_all_unique": pairs.height, "fit_changed": int(learn.sum()),
               "fit_old_for_covariance": int(past.sum()), "fit_trace_top16": float(values[-DIMS:].sum()),
               "drift_cutoff_min_l2": .008, "drift_cutoff_max_l2": .15, "held": {}}
    for name, cut in (("early", (timestamp > FIT_END) & (timestamp <= TUNE_END)), ("late", timestamp > TUNE_END)):
        take = cut & changes
        delta = unit((b[take] - a[take]) @ whiten)
        aa = ((delta @ real)**2).sum(1)
        pp = ((delta @ placebo)**2).sum(1)
        contrast = aa - pp
        outcome["held"][name] = {"item_ids": int(take.sum()), "true_energy": float(aa.mean()),
                                 "placebo_energy": float(pp.mean()), "item_iid_se": float(contrast.std(ddof=1)/np.sqrt(len(contrast)))}
    return whiten, real, placebo, outcome


def geometry(feeds, raw, data, whiten, real, placebo):
    users = unit(np.asarray(feeds["user_embedding"].to_list(), dtype=np.float32))
    user_unit = users @ whiten
    uid = data["row_group"]
    idx = raw[INDEX].to_numpy()
    items = raw["item_id"].to_numpy()
    all_vec = load_vectors(VAL)
    common = np.zeros((len(raw), 4), np.float32)
    true, fake = (np.zeros((len(raw), 3), np.float32) for _ in range(2))
    for start in range(0, len(raw), 8192):
        rows = slice(start,start+8192)
        orig = item_vectors(idx[rows], items[rows], all_vec)
        u = users[uid[rows]]
        item = orig @ whiten
        profile = user_unit[uid[rows]]
        valid = orig.any(1) & u.any(1)
        dot = (item * profile).sum(1)
        a, b = (item ** 2).sum(1), (profile ** 2).sum(1)
        cosine = (orig*u).sum(1)
        common[rows] = np.column_stack((valid, cosine, dot/np.sqrt(a*b).clip(1e-8), np.log1p(a)))
        for basis, target in ((real, true), (placebo, fake)):
            ip, up = item @ basis, profile @ basis
            proj = (ip*up).sum(1)
            aa, bb = (ip**2).sum(1), (up**2).sum(1)
            hi = proj / np.sqrt(aa*bb).clip(1e-8)
            low = (dot-proj) / np.sqrt(((a-aa)*(b-bb)).clip(0)).clip(1e-8)
            target[rows] = np.column_stack((hi, low, aa/a.clip(1e-8))) * valid[:,None]
    return common, true, fake


def fit_rank(frame, data, control, true, fake):
    fit_feeds = data["times"] <= FIT_END
    people = data["users"]
    fit_feeds &= ~np.isin(people, people[~fit_feeds & (people>0)])
    validation_feeds = data["times"] > FIT_END
    fit, hold = (mask[data["row_group"]] for mask in (fit_feeds, validation_feeds))
    fit_sizes = data["groups"][fit_feeds]
    starts = np.r_[0, fit_sizes.cumsum()[:-1]]
    labels = data["candidate_labels"]
    target = labels[fit]/np.repeat(np.add.reduceat(labels[fit], starts),fit_sizes)
    base = data["anchor"]
    reference = score_frame(R02 / "ensemble-validation.parquet",frame.filter(hold)).to_numpy()
    np.testing.assert_array_equal(reference,data["exact_r02"][hold])
    feed,item = (v[hold] for v in data["keys"])
    grades = {"r02":per_feed_ndcg(feed, labels[hold],reference)[1]}
    params = {
        "objective": objective(base[fit],target,starts,fit_sizes), "num_leaves": 15,
        "min_data_in_leaf":256,"learning_rate":.035,"lambda_l2":6,"max_bin":63,
        "num_threads":3,"seed":SEED,"deterministic":True,"force_col_wise":True,
        "verbosity":-1,"metric":"None",
    }
    for name,x in (("control",control),("true",np.column_stack((control,true))),("placebo",np.column_stack((control,fake)))):
        model=lgb.train(params,lgb.Dataset(x[fit],np.zeros(fit.sum(),np.float32)),num_boost_round=48)
        raw = base[hold] + model.predict(x[hold],num_threads=3)
        grades[name]=per_feed_ndcg(feed, labels[hold],ordinal(feed,item,raw))[1]
        print("trained",name,flush=True)
    early=data["times"][validation_feeds]<=TUNE_END
    held_user=people[validation_feeds]
    sizes=data["groups"][validation_feeds]
    report={"fit_feeds":int(fit_feeds.sum()),"slices":{}}
    for split,selected in (("early",early),("late",~early)):
        cases=np.repeat(selected,sizes)
        short=selected & (sizes<=50)
        report["slices"][split]={
            "feeds":int(selected.sum()),
            "covered":int(control[hold][cases,0].sum()),
            "rows":int(cases.sum()),
            "ndcg":{k:float(v[selected].mean()) for k,v in grades.items()},
            "pairs":{k:{
                "all":paired_statistics((grades["true"]-grades[k])[selected],held_user[selected]),
                "short_delta":float((grades["true"]-grades[k])[short].mean()),
                "order_oracle":float(np.maximum(grades["true"]-grades[k],0)[selected].mean()),
            } for k in ("control","placebo","r02")},
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    frame,nn=load_frame()
    data=design(frame,nn)
    feeds,raw,users=reading(frame)
    whiten,real,fake,diag=train_basis(raw,frame,users,args.manifest)
    print(json.dumps(diag),flush=True)
    common, true, placebo = geometry(feeds,raw,data,whiten,real,fake)
    x=np.column_stack((common,data["matrix"],raw.select(NUMERIC).to_numpy()))
    report={"geometry":diag,"ranking":fit_rank(frame,data,x,true,placebo)}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()

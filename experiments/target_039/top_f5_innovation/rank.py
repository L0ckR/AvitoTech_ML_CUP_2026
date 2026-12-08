"""Test f5 forecast error on fixed first-place exchanges across rankers."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import digest, ordinal, paired_bootstrap, per_feed_ndcg
from experiments.target_039.top_swap_fusion.measure import (
    FIT_END, KEYS, R02, SCORES, SID, TUNE_END, choose, load_scores, pair_features, proposals,
)

HERE = Path(__file__).resolve().parent
HISTORY = ("f51", "f52", "gap", "gap2", "days")
SEED = 20261119


def historical(frame, innovations, waves):
    source = pl.read_parquet(innovations)
    columns = [*HISTORY, "predicted_f5", "innovation"]
    if source.select(pl.struct(KEYS).n_unique()).item() != source.height:
        raise ValueError("Historical f5 must have at most one record per candidate")
    source = source.select(*KEYS, *columns).cast({key:frame.schema[key] for key in KEYS})
    if source.join(frame.select(*KEYS), on=KEYS, how="anti").height:
        raise ValueError("Historical f5 file includes unknown randomized candidate keys")
    data = frame.select(*KEYS).join(source, on=KEYS, how="left", validate="1:1", maintain_order="left")
    residual = data["innovation"].cast(pl.Float32).to_numpy()
    present = np.isfinite(residual)
    if not present.any():
        raise ValueError("No candidate has a valid historical innovation")
    if not np.isfinite(data["predicted_f5"].to_numpy()[present]).all():
        raise ValueError("A residual requires a finite forecast")
    ids = np.flatnonzero(present)
    values = data["days"].to_numpy()[ids]
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Historical observations must precede the current slate")
    shuffled = residual.copy()
    category = frame["category_id"].to_numpy()[ids]
    elapsed = np.digitize(values, [3., 5., 7., 10., 14.])
    strata = np.column_stack((waves[ids], category, elapsed))
    ordering = np.lexsort(strata.T)
    grouped = strata[ordering]
    borders = np.r_[0,np.flatnonzero(np.any(grouped[1:] != grouped[:-1], axis=1))+1,len(ids)]
    rng = np.random.default_rng(SEED)
    for lo, hi in zip(borders[:-1],borders[1:],strict=True):
        members = ids[ordering[lo:hi]]
        shuffled[members] = residual[rng.permutation(members)]
    np.testing.assert_array_equal(np.isnan(shuffled), np.isnan(residual))
    history = np.column_stack((present, data.select(HISTORY).cast(pl.Float32).to_numpy()))
    return history, residual, shuffled, present


def interactions(matrix, first, second):
    a,b = matrix[first],matrix[second]
    return np.column_stack((a,b,b-a))


def run(features, threads):
    frame = load_scores(threads)
    feed,item,target = (frame[k].to_numpy() for k in (*KEYS,"target"))
    ids, starts, widths = np.unique(feed,return_index=True,return_counts=True)
    time,user = (frame[k].to_numpy()[starts] for k in ("timestamp","user_id"))
    fit = time <= FIT_END
    early = (time > FIT_END) & (time <= TUNE_END)
    late = time > TUNE_END
    if (int(fit.sum()),int(early.sum()),int(late.sum())) != (7543,2069,4811):
        raise ValueError("Randomized chronology changed")
    active_fit = fit & ((user<=0) | ~np.isin(user,user[~fit]))
    if int(active_fit.sum()) != 7533:
        raise ValueError("Randomized known-user exclusion changed")
    raw = frame.select(SCORES).to_numpy()
    ranks = np.stack([ordinal(feed,item,s) for s in raw.T],axis=1)
    base = ordinal(feed,item,ranks[:,:3].sum(axis=1))
    archive = pl.read_parquet(R02/"ensemble-validation.parquet").sort(*KEYS)
    held = np.repeat(~fit,widths)
    if not frame.filter(held).select(*KEYS,"target").equals(archive.select(*KEYS,"target")):
        raise ValueError("Keys or labels differ from the original holdout")
    np.testing.assert_array_equal(base[held],archive["score"].to_numpy())

    owner, first, alternative = proposals(base,ranks[:,3:].T,feed,item,starts,widths)
    _, common = pair_features(frame,raw,ranks,base,starts,widths,owner,first,alternative)
    numerics = frame.select("f4","f5").cast(pl.Float32).to_numpy()
    common = np.column_stack((common,interactions(numerics,first,alternative))).astype(np.float32,copy=False)
    waves = np.repeat(np.where(fit,0,np.where(early,1,2)), widths)
    history,residual,placebo,known = historical(frame,features,waves)
    past = np.column_stack((common,interactions(history,first,alternative)))
    matrices = {"common":common,"past":past,
                "innovation":np.column_stack((past,interactions(residual[:,None],first,alternative))),
                "shuffled":np.column_stack((past,interactions(placebo[:,None],first,alternative)))}
    discount = 1/np.log2(np.arange(widths.max())+2)
    positives = np.add.reduceat(target,starts).astype(int)
    ideal = np.r_[0.,discount.cumsum()][positives]
    if (ideal<=0).any():
        raise ValueError("The randomized dataset must contain positive labels")
    impact = discount[0]-discount[(widths[owner]-base[alternative]).astype(int)]
    outcome = target[alternative].astype(np.float32)-target[first]
    actual_gain = outcome*impact/ideal[owner]
    weight = 1/(ideal[owner]*np.bincount(owner,minlength=len(ids))[owner])
    train = active_fit[owner]
    short = widths <= 50
    both = known[first] & known[alternative]
    either = known[first] | known[alternative]
    eligible = short[owner] & either
    root = per_feed_ndcg(feed,target,base)[1]
    sid = pl.read_parquet(SID).sort("feed_id")
    np.testing.assert_array_equal(ids[~fit],sid["feed_id"])
    np.testing.assert_allclose(root[~fit],sid["r02"],atol=1e-12,rtol=0)
    paid = (widths[~fit]>=51) & (widths[~fit]<=119)
    incumbent = root.copy()
    incumbent[~fit] = np.where(paid,sid["deployment_behavioral"],root[~fit])

    results, counts = {}, {}
    tree = {"objective":"regression","learning_rate":.05,"num_leaves":12,"min_data_in_leaf":192,
            "lambda_l2":10.,"verbosity":-1,"force_col_wise":True,"deterministic":True,
            "num_threads":threads,"seed":SEED}
    for label, matrix in matrices.items():
        model = lgb.train(tree,lgb.Dataset(matrix[train],label=outcome[train],weight=weight[train]),
                          num_boost_round=64)
        expected = model.predict(matrix,num_threads=threads)*impact
        predicted = choose(np.where(eligible,expected,-np.inf),owner,alternative,len(ids))
        swaps = predicted >= 0
        take = predicted[swaps]
        output = base.copy()
        output[first[take]],output[alternative[take]] = base[alternative[take]],base[first[take]]
        delta = per_feed_ndcg(feed,target,output)[1]-root
        proof = np.zeros(len(ids))
        proof[swaps] = actual_gain[take]
        np.testing.assert_allclose(delta,proof,rtol=0,atol=1e-12)
        if (swaps & ~short).any():
            raise ValueError("Policy must preserve scores outside short feeds")
        results[label] = incumbent+delta
        counts[label] = swaps
    results["sid"] = incumbent
    bounds = {}
    for name, support in (("any",either),("both",both)):
        value = np.zeros(len(ids))
        np.maximum.at(value,owner,np.where(eligible & support,actual_gain,0))
        bounds[name] = value
    comparisons = (("innovation","past"),("innovation","shuffled"),("innovation","sid"),
                   ("past","common"),("common","sid"))
    groups = np.where(user>0,user,-ids.astype(np.int64)-1)
    validation = {}
    for name, split in (("early",early),("late",late)):
        validation[name] = {
            "feeds":int(split.sum()),"short_feeds":int((split & short).sum()),
            "covered_short_feeds_any":int(len(np.unique(owner[split[owner]&eligible&either]))),
            "covered_short_feeds_both":int(len(np.unique(owner[split[owner]&eligible&both]))),
            "short_proposals":int((split[owner]&short[owner]).sum()),
            "any_covered_short_proposals":int((split[owner]&eligible).sum()),
            "both_covered_short_proposals":int((split[owner]&eligible&both).sum()),
            "oracle_bound":{k:float(v[split].mean()) for k,v in bounds.items()},
            "swapped_feeds":{k:int((v&split).sum()) for k,v in counts.items()},
            "ndcg":{k:float(v[split].mean()) for k,v in results.items()},
            "paired":{f"{a}_vs_{b}":paired_bootstrap((results[a]-results[b])[split],groups[split])
                      for a,b in comparisons},
            "short_only_paired":{f"{a}_vs_{b}":paired_bootstrap((results[a]-results[b])[split&short],groups[split&short])
                                 for a,b in comparisons},
        }
    return {"protocol_sha256":digest(HERE/"rank-protocol.json"),"feature_sha256":digest(features),
            "fit_feeds":int(active_fit.sum()),"fit_pairs":int(train.sum()),
            "known_candidate_rows":int(known.sum()),"shuffled_candidate_rows":int((known&(placebo!=residual)).sum()),
            "validation":validation}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    result = run(args.features,args.threads)
    temporary = args.output.with_suffix(".json.partial")
    temporary.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    temporary.replace(args.output)

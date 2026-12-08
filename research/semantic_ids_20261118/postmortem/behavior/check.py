"""Out-of-time behavior transition probe for two-level semantic IDs."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
SID = HERE.parents[1]
ROOT = SID.parents[1]
sys.path[:0] = [str(SID), str(ROOT / "experiments/neural_fulltrain_20261117"),
                str(ROOT / "experiments/neural_hypotheses_20261117")]
from quantize import encode, load_vectors, TRAIN
from compare import checked_scores, per_feed_ndcg
from joint_analysis import paired_statistics

VAL = Path("/tmp/avito-model-plan/real_val")
INDEX = "history__item_id__embedding_idx"
IDS = "history__item_id"
CAT = "history__category_id"
STATES = 4096


def split_codes(root, indices, books):
    vectors = load_vectors(root)
    mapping = np.full(len(vectors) + 1, -1, np.int16)
    for start in range(0, len(indices), 65536):
        idx = indices[start:start + 65536]
        pair = encode(vectors[idx], books)
        valid = pair[:, 0] >= 0
        mapping[idx[valid]] = 64 * pair[valid, 0] + pair[valid, 1]
    return mapping


def read_histories(root, eval_only=False):
    history = [IDS, INDEX, CAT]
    files = sorted((root / "impressions").glob("*.parquet"))
    frame = pl.scan_parquet(files)
    if eval_only:
        frame = frame.filter(pl.col("timestamp") > 1790110848)
    frame = frame.select("feed_id", "timestamp", "user_id",
                         *[pl.col(n).list.head(32).alias(n) for n in history],
                         *(["item_id", "item_id__embedding_idx"] if eval_only else []))
    if eval_only:
        return frame.sort("feed_id").collect()
    return (frame.filter(pl.col("user_id") > 0).sort("timestamp", "feed_id")
            .unique("user_id", keep="first", maintain_order=True).collect())


def history_codes(items, idx, cats, mapping):
    seen = set()
    seq, categories = [], []
    for item, j, cat in zip(items, idx, cats):
        if item > 0 and item not in seen and j >= 0 and mapping[j] >= 0:
            seen.add(item)
            seq.append(mapping[j])
            categories.append(cat)
    return np.asarray(seq, dtype=np.int32), np.asarray(categories, dtype=np.int32)


def add_edges(table, seq):
    np.add.at(table, (seq[1:], seq[:-1]), 1)


def backed_off(table, static):
    # Back off source full prefix to source coarse code, then to marginal target SID.
    coarse = table.reshape(64, 64, STATES).sum(axis=1, dtype=np.float64)
    coarse = (coarse + 250 * static) / (coarse.sum(axis=1, keepdims=True) + 250)
    probs = np.empty_like(table, dtype=np.float32)
    for group in range(64):
        idx = slice(64 * group, 64 * (group + 1))
        probabilities = table[idx].astype(np.float64) + 50 * coarse[group]
        probs[idx] = probabilities / probabilities.sum(axis=1, keepdims=True)
    return probs


def train(frame, mapping, strict):
    true, shuffled = [np.zeros((STATES, STATES), dtype=np.int32) for _ in range(2)]
    categories = np.zeros((128, STATES), dtype=np.int32)
    rng = np.random.default_rng(17540)
    eligible = 0
    for items, idx, cats in frame.select(IDS, INDEX, CAT).iter_rows():
        if strict:
            seq, category = history_codes(items[::-1], idx[::-1], cats[::-1], mapping)
            seq, category = seq[::-1], category[::-1]
        else:
            seq, category = history_codes(items, idx, cats, mapping)
        if len(seq) < 5:
            continue
        eligible += 1
        randomized = seq.copy()
        rng.shuffle(randomized[1:-1])
        add_edges(true, seq)
        add_edges(shuffled, randomized)
        np.add.at(categories, (category[:-1], seq[:-1]), 1)
    raw = true.sum(axis=0)
    np.testing.assert_array_equal(raw, shuffled.sum(axis=0))
    np.testing.assert_array_equal(true.sum(axis=1), shuffled.sum(axis=1))
    np.testing.assert_array_equal(raw, categories.sum(axis=0))
    static = (raw + .5) / (raw.sum() + .5 * STATES)
    coarse = conditional(static)
    categories = categories.reshape(128, 64, 64) + 50 * coarse.reshape(64, 64)
    categories /= categories.sum(axis=2, keepdims=True)
    return static, categories, [backed_off(table, static) for table in (true, shuffled)], {
        "eligible_source_users":eligible, "training_transitions":int(raw.sum())}


def mixture(seq, table):
    window = seq[:4]
    w = 2.0 ** (-np.arange(len(window)))
    return np.einsum("i,ij->j", w / w.sum(), table[window])


def conditional(prob):
    blocks = prob.reshape(64,64)
    return (blocks / blocks.sum(axis=1, keepdims=True)).flatten()


def measure_history(seq, category, static, cat_prior, tables):
    target = seq[0]
    coarse, fine = divmod(target, 64)
    prior = conditional(static)[64*coarse:64*(coarse+1)]
    c_prior = cat_prior[category,coarse]
    result = {"full_static":-np.log2(static[target]), "fine_static":-np.log2(prior[fine]),
              "fine_category":-np.log2(c_prior[fine])}
    for tag, table in zip(("true","shuffle"), tables):
        dist = mixture(seq[1:], table)
        cond = conditional(dist)[64*coarse:64*(coarse+1)]
        cat_adjusted = c_prior * (cond / prior)
        result["full_"+tag] = -np.log2(dist[target])
        result["fine_"+tag] = -np.log2(cond[fine])
        result["category_"+tag] = -np.log2(cat_adjusted[fine] / cat_adjusted.sum())
    return result


def get_stats(diff, clusters, unit):
    old = paired_statistics(np.asarray(diff), np.asarray(clusters))
    return {"delta_"+unit:old["delta_ndcg"], "ci95":old["ci95"], "p_two_sided":old["p_signflip_two_sided"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true")
    strict = parser.parse_args().strict
    with np.load(SID / "codebooks.npz") as f:
        books = (f["first"], f["second"])
    tr, val = read_histories(TRAIN), read_histories(VAL, True)
    if tr["timestamp"].max() >= val["timestamp"].min():
        raise ValueError("Out-of-time requirement failed")
    unique = lambda series: series.explode().drop_nulls().filter(series.explode().drop_nulls() >= 0).unique().sort().to_numpy()
    source_mapping = split_codes(TRAIN, unique(tr[INDEX]), books)
    val_indices = np.union1d(unique(val[INDEX]), unique(val["item_id__embedding_idx"]))
    validation_mapping = split_codes(VAL, val_indices, books)
    static, cat_prior, tables, summary = train(tr, source_mapping, strict)
    print("fit",summary,flush=True)
    prior = conditional(static)
    base = checked_scores(ROOT / "solution/history-neural-fulltrain-r02/ensemble-validation.parquet", labels=True)
    per = pl.read_parquet(ROOT / "experiments/neural_fulltrain_20261117/comparison-r02/per_feed.parquet").sort("feed_id")
    initial = base["score"].to_numpy()
    feeds, items, labels = (base[k].to_numpy() for k in ("feed_id","item_id","target"))
    choices = {k:np.zeros_like(initial) for k in ("true","shuffle")}
    coverage = np.zeros(len(items),bool)
    train_users = set(tr["user_id"])
    probe = {}
    start = 0
    for feed,time,user,h_ids,h_idx,h_cat,item,idx in val.iter_rows():
        seq,cats = history_codes(h_ids,h_idx,h_cat,validation_mapping)
        target_is_new = True
        if strict and len(seq):
            first = next(i for i,(k,j) in enumerate(zip(h_ids,h_idx))
                         if k>0 and j>=0 and validation_mapping[j]>=0)
            target_is_new = h_ids[first] not in h_ids[first+1:]
        if user > 0 and user not in train_users and len(seq)>=5 and target_is_new:
            if user not in probe or (time,feed)<probe[user][:2]:
                probe[user] = (time,feed,measure_history(seq,cats[0],static,cat_prior,tables))
        order = np.argsort(item)
        n = len(item)
        span = slice(start,start+n)
        if not np.all(feeds[span]==feed) or not np.array_equal(items[span],np.asarray(item)[order]):
            raise ValueError("Evaluation candidate key mismatch")
        itemcodes = validation_mapping[np.asarray(idx)[order]]
        valid = (len(seq)>0) & (itemcodes>=0) & (items[span]>0)
        coverage[span] = valid
        for name, table in zip(("true","shuffle"),tables):
            score = initial[span].astype(np.float64) / n
            if valid.any():
                cond = conditional(mixture(seq,table))
                x = np.log2(cond[itemcodes[valid]] / prior[itemcodes[valid]])
                score[valid] += .05 * (rankdata(x) - (1+valid.sum())/2) / valid.sum()
            idx_order = np.lexsort((-initial[span],-np.round(score,12)))
            choices[name][start+idx_order] = np.arange(n,0,-1)
        start += n
    assert start==len(base)
    ids, baseline = per_feed_ndcg(feeds,labels,initial)
    np.testing.assert_array_equal(per["feed_id"],ids)
    np.testing.assert_allclose(baseline,per["full_three_seed_ensemble"],atol=1e-12,rtol=0)
    rates = {k:per_feed_ndcg(feeds,labels,v)[1] for k,v in choices.items()}
    output={"source":{**summary,"unique_users_considered":len(tr),"time_max":tr["timestamp"].max()},
            "validation_time_min":val["timestamp"].min(),"splits":{}}
    for split,flag in (("tune",True),("late",False)):
        m = per["tuning"].to_numpy()==flag
        trace = [(u,values) for u,(time,_,values) in probe.items() if (time<=1790233728)==flag]
        users = [u for u,_ in trace]
        measures = {k:np.asarray([v[k] for _,v in trace]) for k in trace[0][1]}
        hist = {"unique_new_users":len(trace),"bits":{k:float(v.mean()) for k,v in measures.items()}}
        for variant, ref in (("full_true","full_static"),("full_true","full_shuffle"),
                             ("fine_true","fine_static"),("fine_true","fine_shuffle"),
                             ("category_true","fine_category"),("category_true","category_shuffle")):
            hist[variant+"_saving_vs_"+ref] = get_stats(measures[ref]-measures[variant],users,"bits_saved")
        rowmask = np.isin(feeds,ids[m])
        ranking = {"rows":int(rowmask.sum()),"feeds":int(m.sum()),"coverage":float(coverage[rowmask].mean()),
                   "ndcg":{k:float(v[m].mean()) for k,v in {**rates,"r02":baseline}.items()}}
        for ref,v in (("r02",baseline),("shuffle",rates["shuffle"])):
            ranking["true_vs_"+ref]=get_stats((rates["true"]-v)[m], per["user_cluster"].to_numpy()[m],"ndcg")
        output["splits"][split]={"held_out_history":hist,"candidate_ranking":ranking}
    (HERE/("strict-results.json" if strict else "results.json")).write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps({k:{'aux':v['held_out_history']['category_true_saving_vs_category_shuffle'],
                          'rank':v['candidate_ranking']['true_vs_r02']} for k,v in output['splits'].items()}))


if __name__=="__main__":
    main()

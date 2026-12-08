"""Position-standardized semantic-prefix engagement from past production data."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent), str(ROOT / "experiments/neural_fulltrain_20261117"),
                str(ROOT / "experiments/neural_hypotheses_20261117")]
from quantize import TRAIN, encode, load_vectors
from compare import per_feed_ndcg
from joint_analysis import paired_statistics

VAL = Path("/tmp/avito-model-plan/real_val")
K = 64
GROUPS = 128 * 4
POSITIONS = 9 * 5
FIELDS = ["item_id", "category_id", "item_id__embedding_idx", "pos", "target"]


def fit_source(source, ix):
    item, cat, position, edge, label, code = (source[k][ix] for k in ("item", "cat", "pos", "edge", "y", "code"))
    seen, inverse, counts = np.unique(item, return_inverse=True, return_counts=True)
    bins = np.searchsorted([1, 3, 9], counts, side="left").astype(np.int32)
    group = cat.astype(np.int32) * 4 + bins[inverse]
    slot = np.searchsorted([0,2,4,9,19,39,79,159], position, side="left").astype(np.int32)*5 + edge
    base = group * POSITIONS + slot
    freq = np.bincount(slot, minlength=POSITIONS)
    pr_slot = np.divide(np.bincount(slot, weights=label, minlength=POSITIONS), freq,
                        out=np.zeros(POSITIONS), where=freq > 0)
    n = np.bincount(base, minlength=GROUPS*POSITIONS)
    y = np.bincount(base, weights=label, minlength=GROUPS*POSITIONS)
    p = ((y + 100*np.tile(pr_slot, GROUPS)) / (n+100))[base]
    ok = code[:,0] >= 0
    group, label, p = group[ok], label[ok], p[ok]
    left, right = code[ok].astype(np.int32).T
    def level(key, expected, cells):
        obs = np.bincount(key, weights=label, minlength=cells)
        exp = np.bincount(key, weights=expected, minlength=cells)
        return (obs+20) / (exp+20)
    lkey, rkey = group*K+left, group*K+right
    left_ratio = level(lkey,p,GROUPS*K)
    right_ratio = level(rkey,p,GROUPS*K)
    combo = lkey*K + right
    combo_ratio = level(combo, p * left_ratio[lkey], GROUPS*K*K)
    return {"seen":seen, "bins":bins, "left":left_ratio,"right":right_ratio,"combo":combo_ratio,
            "support": np.bincount(combo,minlength=GROUPS*K*K), "n":len(item), "known_code_n":int(ok.sum())}


def train_vectors(parts, books):
    store = load_vectors(TRAIN)
    chunks = []
    for i, path in enumerate(parts):
        raw = pl.read_parquet(path,columns=FIELDS + ["timestamp"])
        assert raw["timestamp"].max() < 1790110848
        frame = (raw.with_columns(pl.col("pos").list.max().alias("maximum"))
                 .select(FIELDS + ["maximum"]).explode(FIELDS)
                 .with_columns((pl.col("maximum") - pl.col("pos")).clip(0,4).cast(pl.Int8).alias("edge"),
                               pl.lit(i,dtype=pl.UInt8).alias("part")).drop("maximum"))
        chunks.append(frame)
    flat = pl.concat(chunks)
    del chunks
    ids = flat["item_id__embedding_idx"].to_numpy()
    valid = ids >= 0
    unique_idx, inv = np.unique(ids[valid],return_inverse=True)
    unique_codes = np.empty((len(unique_idx),2),np.int16)
    for j in range(0,len(unique_idx),16384):
        span = slice(j,j+16384)
        unique_codes[span] = encode(store[unique_idx[span]],books)
    result = {"code":np.full((len(ids),2),-1,np.int16)}
    result["code"][valid] = unique_codes[inv]
    for k,col in dict(part="part",item="item_id",cat="category_id",pos="pos",edge="edge",y="target").items():
        result[k] = flat[col].to_numpy()
    return result


def load_val(books):
    raw = (pl.scan_parquet(sorted((VAL / "impressions").glob("*.parquet"))).filter(pl.col("timestamp") > 1790110848)
           .select("feed_id","item_id","category_id","item_id__embedding_idx","target","timestamp","user_id")
           .explode("item_id","category_id","item_id__embedding_idx","target").sort("feed_id","item_id").collect())
    baseline = pl.read_parquet(ROOT/"solution/history-neural-fulltrain-r02/ensemble-validation.parquet").sort("feed_id","item_id")
    assert raw.select("feed_id","item_id","target").equals(baseline.select("feed_id","item_id","target"))
    idx = raw["item_id__embedding_idx"].to_numpy()
    codes = np.full((len(idx),2),-1,np.int16)
    valid = idx >= 0
    store = load_vectors(VAL)
    codes[valid] = encode(store[idx[valid]], books)
    return raw.with_columns(baseline["score"].alias("baseline")), codes


def evaluate(table,raw,codes,full):
    item, cat, base, feed, y = (raw[k].to_numpy() for k in ("item_id","category_id","baseline","feed_id","target"))
    ids, starts, n = np.unique(feed,return_index=True,return_counts=True)
    known = table["seen"]
    match = np.searchsorted(known,item)
    clipped = np.minimum(match,len(known)-1)
    seen = (match<len(known)) & (known[clipped] == item)
    group = 4 * cat.astype(np.int32) + np.where(seen,table["bins"][clipped],0)
    valid = codes[:,0] >= 0
    left, right = np.maximum(codes,0).astype(np.int32).T
    lc, rc = group*K+left,group*K+right
    both = lc*K+right
    log_left = np.log(table["left"][lc])
    variants={"prefix":log_left+np.log(table["combo"][both]),"coarse":log_left,"suffix":np.log(table["right"][rc])}
    available = {}
    for name, values in variants.items():
        scores = np.empty(len(base),np.float32)
        for start,size in zip(starts,n):
            sl = slice(start,start+size)
            ok = valid[sl]
            new = base[sl].astype(np.float64)/size
            if ok.any():
                ranks = rankdata(values[sl][ok])
                new[ok] += .05*(ranks - (len(ranks)+1)/2)/len(ranks)
            order=np.lexsort((-base[sl],-np.round(new,12)))
            scores[start+order]=np.arange(size,0,-1)
        available[name]=per_feed_ndcg(feed,y,scores)[1]
    available["r02"]=per_feed_ndcg(feed,y,base)[1]
    meta=raw.select("timestamp","user_id")[starts]
    users=np.where(meta["user_id"].to_numpy()>0,meta["user_id"].to_numpy(),-1-ids)
    out={"training_rows":table["n"],"known_vector_training_rows":table["known_code_n"],"splits":{}}
    pvals=[]
    for split,tune in [("tuning",True),("late",False)]:
        ok = (meta["timestamp"].to_numpy()<=1790233728) == tune
        rows = np.repeat(ok,n)
        cold = rows & ~seen
        positive = y > 0
        occupied = valid & (table["support"][both] > 0)
        block={"feeds":int(ok.sum()),"ndcg":{name:float(v[ok].mean()) for name,v in available.items()},
               "candidate_known_code_share":float(valid[rows].mean()),"unseen_item_share":float((~seen)[rows].mean()),
               "unseen_item_positive_share":float((~seen)[rows & positive].mean()),
               "known_category_frequency_prefix_on_unseen":float(occupied[cold].mean()),
               "known_category_frequency_prefix_on_unseen_positives":float(occupied[cold & positive].mean())}
        if full:
            for name in ["r02","coarse","suffix"]:
                delta = (available["prefix"]-available[name])[ok]
                r = paired_statistics(delta,users[ok])
                pvals.append(r["p_signflip_two_sided"] if r["delta_ndcg"]>0 else 1.)
                block.setdefault("comparisons",{})[name] = r
        out["splits"][split]=block
    if full:
        out["replicability_positive_p"]=max(pvals)
    return out


def main():
    desc=json.loads((HERE.parent/"quantizer.json").read_text())
    parts=[TRAIN/"impressions"/f for f in desc["parts"]]
    assert len(parts)==len(set(parts))==16
    with np.load(HERE.parent/"codebooks.npz") as z:
        books=z["first"],z["second"]
    source=train_vectors(parts,books)
    val, code=load_val(books)
    out={"books_sha256":hashlib.sha256((HERE.parent/"codebooks.npz").read_bytes()).hexdigest(),
         "source_parts":[p.name for p in parts]}
    for name,ix in [("all16",slice(None)),("even",source["part"]%2==0),("odd",source["part"]%2==1)]:
        table=fit_source(source,ix)
        out[name]=evaluate(table,val,code,name=="all16")
    (HERE/"results.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out["all16"]["replicability_positive_p"])


if __name__ == "__main__":
    main()

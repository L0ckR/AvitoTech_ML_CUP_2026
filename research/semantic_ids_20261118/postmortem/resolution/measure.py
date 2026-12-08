"""Measure code resolution within real slates; fits only a label-free third residual book."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
QUANT = HERE.parents[1]
sys.path.insert(0, str(QUANT))
from quantize import TRAIN, K, assign, fit_book, load_vectors, unit

VAL = Path("/tmp/avito-model-plan/real_val")
FIT_END, TUNE_END = 1790110848, 1790233728


def hash64(ids):
    z = ids.astype(np.uint64) + np.uint64(17543) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def fit():
    manifest = json.loads((QUANT / "quantizer.json").read_text())
    files = sorted((TRAIN / "impressions").glob("*.parquet"))
    if [f.name for f in files] != manifest["parts"]:
        raise ValueError("Changed production source files")
    ix = (pl.scan_parquet(files).select(pl.col("item_id__embedding_idx").explode().alias("ix"))
          .filter(pl.col("ix") >= 0).unique().sort("ix").collect()["ix"].to_numpy())
    if len(ix) != manifest["unique_production_candidate_vector_indices"]:
        raise ValueError("Changed production source items")
    selected = np.sort(np.random.default_rng(17540).choice(ix,65536,replace=False))
    residual = unit(load_vectors(TRAIN)[selected])
    residual = residual[residual.any(axis=1)]
    with np.load(QUANT / "codebooks.npz") as source:
        books = [source["first"], source["second"]]
    for i,b in enumerate(books, start=1):
        residual -= b[assign(residual,b)]
        np.testing.assert_allclose(np.square(residual).sum(axis=1).mean(),manifest["mean_squared_norm"][i],rtol=1e-6)
    third = fit_book(residual,np.random.default_rng(17543))
    record = {"books12_sha256":hashlib.sha256((QUANT/"codebooks.npz").read_bytes()).hexdigest(),
              "selected_train_indices_sha256":hashlib.sha256(selected.astype("<i8").tobytes()).hexdigest(),
              "third_centers_sha256":hashlib.sha256(third.tobytes()).hexdigest(),
              "valid_fit_vectors":len(residual)}
    return [*books,third],record


def load_val(books):
    cols=["item_id", "item_id__embedding_idx", "target"]
    frame = (pl.scan_parquet(sorted((VAL/"impressions").glob("*.parquet")))
             .filter(pl.col("timestamp") > FIT_END).select("feed_id","timestamp",*cols)
             .explode(*cols).sort("feed_id","item_id").collect())
    ix=frame["item_id__embedding_idx"].to_numpy()
    item=frame["item_id"].to_numpy()
    valid=(ix>=0)&(item>0)
    codes=np.full((len(frame),3),-1,np.int32)
    energy=np.zeros((len(frame),3),np.float32)
    table=load_vectors(VAL)
    for start in range(0,len(ix),16384):
        active=np.flatnonzero(valid[start:start+16384])+start
        x=unit(table[ix[active]])
        good=x.any(axis=1)
        valid[active[~good]]=False
        active,x=active[good],x[good]
        for j,b in enumerate(books):
            a=assign(x,b)
            codes[active,j]=a
            x-=b[a]
            energy[active,j]=np.square(x).sum(axis=1)
    pair = codes[:,0]*K+codes[:,1]
    random = pair*K+(hash64(item)%K).astype(np.int32)
    return frame,valid,energy,{"depth2":pair,"depth3":pair*K+codes[:,2],"hash3":random}


def stats(feed,codes,target):
    # A group's code can appear among positives and negatives on the same feed.
    # The composite integer key is collision-free for all codes compared here.
    key=feed.astype(np.int64)*(K**3)+codes
    positive=target==1
    _,counts=np.unique(codes,return_counts=True)
    overlaps=np.isin(key[positive],np.unique(key[~positive]))
    frequencies=counts/counts.sum()
    return {"distinct_codes":len(counts),"effective_codes":float(np.exp(-np.dot(frequencies,np.log(frequencies)))),
            "all_slots_in_singleton_codes_fraction":float((counts==1).sum()/len(codes)),
            "positives_with_same_feed_negative":int(overlaps.sum()), "valid_positives":int(positive.sum()),
            "fraction_of_valid_positives":float(overlaps.mean())}


def main():
    books,results=fit()
    frame,valid,energy,codes=load_val(books)
    feed=frame["feed_id"].to_numpy()
    time=frame["timestamp"].to_numpy()
    target=frame["target"].to_numpy()
    results["splits"]={}
    for label,mask,num in (("tune",time<=TUNE_END,2069),("late",time>TUNE_END,4811)):
        if len(np.unique(feed[mask])) != num: raise ValueError("Chronological split changed")
        active=mask&valid
        report={"feeds":num,"total_positives":int(target[mask].sum()),"valid_slots":int(active.sum()),
                "mean_residual_squared_norm_after_each_level":energy[active].mean(axis=0,dtype=np.float64).tolist()}
        for key,x in codes.items():
            report[key]=stats(feed[active],x[active],target[active])
        results["splits"][label]=report
    (HERE/"results.json").write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps(results["splits"]))


if __name__=="__main__":
    main()

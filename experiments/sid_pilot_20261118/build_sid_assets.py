"""Bundle the frozen train-only books and category-conditional CDF of joint codes."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
BOOK_DIR = HERE.parents[1] / "research/semantic_ids_20261118"
sys.path.insert(0,str(BOOK_DIR))
from quantize import TRAIN, encode, load_vectors

SAMPLE_SEED = 31671
HASH_SEED = 6661118
SAMPLE_SIZE = 131072


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(train, book_dir, output):
    source = json.loads((book_dir/"quantizer.json").read_text())
    parts = [train/"impressions"/f for f in source["parts"]]
    if len(set(parts)) != 16 or any(not p.is_file() for p in parts):
        raise ValueError("Missing one of the frozen 16 source production shards")
    scan = pl.scan_parquet(parts)
    t_min,t_max = scan.select(pl.col("timestamp").min().alias("min"),pl.col("timestamp").max().alias("max")).collect().row(0)
    if t_max >= 1790035200:
        raise ValueError("Expected production-only sources preceding randomized val")
    cols = ["item_id","category_id","item_id__embedding_idx"]
    # One vote per distinct available listing. Pick the smallest available vector index
    # deterministically if a listing has several eligible historical observations.
    candidates = (scan.select(cols).explode(cols).filter((pl.col("item_id")>0) & (pl.col(cols[2])>=0))
                  .sort("item_id",cols[2],"category_id").unique("item_id",keep="first",maintain_order=True).collect())
    ix = np.sort(np.random.default_rng(SAMPLE_SEED).choice(len(candidates),SAMPLE_SIZE,replace=False))
    sample = candidates[ix]
    ids,cat,idx = (sample[k].to_numpy() for k in cols)
    assert len(np.unique(ids)) == SAMPLE_SIZE and np.all((cat>=0)&(cat<128))
    with np.load(book_dir/"codebooks.npz") as z:
        books = z["first"],z["second"]
    joint = encode(load_vectors(train)[idx],books)
    ok = joint[:,0]>=0
    if int(ok.sum())<65536:
        raise ValueError("Too few distinct available training items for the hash control")
    group = cat[ok].astype(np.int32)*4096 + joint[ok,0].astype(np.int32)*64 + joint[ok,1]
    counts = np.bincount(group,minlength=128*4096).reshape(128,4096)
    categories = np.vstack([counts,counts.sum(axis=0)])
    cdf = categories.cumsum(axis=1,dtype=np.uint32)
    np.savez_compressed(output,first=books[0],second=books[1],cdf=cdf,hash_seed=np.uint64(HASH_SEED))
    report = {"asset_sha256":digest(output),"books_sha256":digest(book_dir/"codebooks.npz"),
              "source_parts":[p.name for p in parts],"source_timestamp_min":t_min,"source_timestamp_max":t_max,
              "source_unique_item_ids_with_embedding_index":len(candidates),"sample_seed":SAMPLE_SEED,"hash_seed":HASH_SEED,
              "sampled_unique_item_ids":len(ids),"sampled_nonzero_unique_item_ids":int(ok.sum()),
              "sampled_sorted_item_ids_sha256":hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),
              "populated_categories":int((cdf[:-1,-1]>0).sum()),"global_distinct_prefixes":int(np.count_nonzero(counts.sum(0))),
              "sample_size_by_category":{str(cat):int(n) for cat,n in enumerate(cdf[:-1,-1]) if n},
              "construction":"Each unique, nonzero-vector training item contributes once. Last CDF row = global fallback for unobserved category."}
    output.with_suffix(".json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:report[k] for k in ("asset_sha256","sampled_nonzero_unique_item_ids","populated_categories")}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train",type=Path,default=TRAIN)
    p.add_argument("--books",type=Path,default=BOOK_DIR)
    p.add_argument("--output",type=Path,default=HERE/"sid_assets.npz")
    a = p.parse_args()
    main(a.train,a.books,a.output)

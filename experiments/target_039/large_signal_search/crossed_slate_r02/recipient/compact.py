"""Materialize the native int8 vectors used by the selected donor snapshots."""
import json
import os

import numpy as np
import polars as pl

from ....observation_model.neural_cache import SOURCE
from .score import embedding_bank
from .stage import WORK


def main():
    source = embedding_bank(SOURCE)
    frame = pl.read_parquet(WORK/"snapshots.parquet")
    column = "history__item_id__embedding_idx"
    raw = frame[column].explode().drop_nulls().to_numpy()
    allowed = np.unique(raw[raw >= 0])
    temp = WORK/"vector-writing.npy"
    vectors = np.lib.format.open_memmap(temp, mode="w+", dtype=source.dtype, shape=(len(allowed),source.shape[1]))
    for first in range(0,len(allowed),32768):
        w = slice(first, first+32768)
        vectors[w] = source[allowed[w]]
    vectors.flush()
    rng = np.random.default_rng(11212)
    test = rng.choice(len(allowed),10000,replace=False)
    np.testing.assert_array_equal(vectors[test],source[allowed[test]])
    os.replace(temp, WORK/"vectors.npy")
    np.save(WORK/"original-embedding-indices.npy",allowed)
    print(json.dumps(dict(selected=len(allowed), observations=len(raw), original_bank=len(source))),flush=True)


if __name__ == "__main__":
    main()

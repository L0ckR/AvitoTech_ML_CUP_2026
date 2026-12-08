"""Resolve source embedding indices to exact listing IDs and check the mapping over all 512 shards."""

import json
import numpy as np
import polars as pl
from .data import WORK, HERE, FILES, H, RAW_TRAIN, embeddings


def main():
    table = np.lib.format.open_memmap(
        WORK / "idx-to-id.npy",
        mode="w+",
        dtype="i4",
        shape=(len(embeddings(RAW_TRAIN)),),
    )
    table[:] = 0
    unique_conflicts = np.zeros(len(table), bool)
    checked = 0
    for j, path in enumerate(FILES):
        z = pl.read_parquet(path, columns=["feed_id", H[0], H[1]]).filter(
            pl.col(H[0]).list.len() > 0
        )
        item = z[H[0]].explode().to_numpy()
        idx = z[H[1]].explode().to_numpy()
        use = (item > 0) & (idx >= 0)
        item, idx = item[use], idx[use]
        prior = table[idx]
        a = idx[(prior != 0) & (prior != item)]
        table[idx] = item
        b = idx[table[idx] != item]
        unique_conflicts[a] = True
        unique_conflicts[b] = True
        checked += len(idx)
    table[unique_conflicts] = -1
    table.flush()
    report = dict(
        rows_seen=checked,
        unique_vectors_with_positive_id=int((table > 0).sum()),
        ambiguous_indices=int(unique_conflicts.sum()),
    )
    (HERE / "catalog.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

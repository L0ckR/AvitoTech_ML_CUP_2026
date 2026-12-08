import json

import numpy as np
import polars as pl
from scipy.stats import rankdata

from .stage import FILES, HERE, RAW_TRAIN, SCORES, WORK, embeddings, parts


def order_statistics(values):
    n = len(values)
    if n < 2 or values.std() < 1e-6:
        return np.zeros(5)
    z = (values - values.mean()) / values.std()
    head = max(1, n // 5)
    return np.array([
        np.dot(z, np.linspace(1, -1, n)) * np.sqrt(3 / n),
        z[:head].sum() / np.sqrt(head * (1 - head / n)),
        abs(np.diff(z)).mean(),
        (np.dot(z[:-1], z[1:]) + 1) / np.sqrt(n - 1),
        abs(z.cumsum()).max() / np.sqrt(n),
    ])


def reference(row, bank, codes):
    order = np.argsort(row["pos"])
    pos = np.asarray(row["pos"])[order]
    active = pos < pos[-1] - 2
    source = [np.asarray(row["rank2"], dtype=float)]
    for name in ("f1", "f2", "f3", "f4", "f5"):
        values = np.asarray(row[name], dtype=float)[order]
        source.append(np.nan_to_num(rankdata(values, nan_policy="omit")))
    idx = np.asarray(row["item_id__embedding_idx"], dtype=int)[order]
    vectors = np.asarray(bank[idx.clip(0)], dtype=float)
    user = np.asarray(row["user_embedding"], dtype=float)
    cosine = (vectors @ user) / (np.linalg.norm(vectors, axis=1).clip(1) * max(1, np.linalg.norm(user)))
    cosine[idx < 0] = 0
    source.append(cosine)
    cols = [v for x in source for v in order_statistics(x[active])]
    category = np.asarray(row["category_id"])[order][active]
    code = np.where(idx >= 0, codes[idx.clip(0)].astype(int), -1)[active]
    for kind, ids in enumerate((category, code // 64, code)):
        for gap in (1, 2):
            same = ids[:-gap] == ids[gap:]
            if kind:
                same &= ids[:-gap] >= 0
            cols.append(same.mean() if len(same) else 0)
    return cols


def main():
    bank = embeddings(RAW_TRAIN)
    codes = np.load("/tmp/avito-revisit-duels/rq-train.npy", mmap_mode="r")
    errors, sizes = [], []
    for part in parts[::16]:
        name = part["input"]
        shard = int(name.split("-")[1])
        archive = pl.read_parquet(WORK / f"{shard:03}.parquet")
        tensor = np.load(WORK / f"{shard:03}.npy", mmap_mode="r")
        index = np.linspace(0, len(archive) - 1, 16, dtype=int)
        selection = archive[index]["feed_id"]
        fields = ["feed_id", "pos", "item_id__embedding_idx", "user_embedding", "category_id", "f1", "f2", "f3", "f4", "f5"]
        raw = pl.scan_parquet(FILES[name]).select(fields).filter(pl.col("feed_id").is_in(selection.implode())).collect()
        teachers = pl.read_parquet(SCORES / part["output"], columns=["feed_id", "rank2"])
        rows = raw.join(teachers, on="feed_id").sort("feed_id")
        assert rows["feed_id"].equals(selection)
        values = np.array([reference(row, bank, codes) for row in rows.iter_rows(named=True)])
        errors.append(abs(tensor[index, 0] - values))
        sizes.extend(rows["pos"].list.len().to_list())
    err = np.vstack(errors)
    assert err.shape == (64, 41) and np.max(err) < 1e-4
    result = dict(feeds=len(err), shards=len(errors), lengths=[min(sizes), max(sizes)], statistics=err.shape[1],
                  max_abs_error=float(err.max()), mean_abs_error=float(err.mean()))
    (HERE / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()

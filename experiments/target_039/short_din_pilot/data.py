"""Export leakage-checked Avito histories and short-feed candidates for the DIN pilot."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.target_039.action_trajectory.measure import FIELDS, FIT_END as P_END, HOLD_START
from experiments.target_039.learner.fit import FIT_END, TUNE_END


WINDOW = 32
ANCHORS = (0, 2, 4, 8, 12, 16, 20, 24)
HISTORY = tuple(f"history__{field}" for field in FIELDS)
INVENTORY = Path("/tmp/avito-hindsight-expanded-039/inventory.json")
P_STORE = Path("/tmp/avito-ml-cup-2026/neural-raw/train/item_embeddings/data.memmap")
VAL = Path("/tmp/avito-model-plan/real_val")


def vectors(path):
    return np.memmap(path, mode="r", dtype=np.int8).reshape(-1, 128)


def lookup(store, indices):
    valid = indices >= 0
    result = np.zeros((len(indices), 128), dtype=np.int8)
    result[valid] = store[indices[valid]]
    return result


def normalize(v):
    raw = v.astype(np.float32)
    return raw / np.maximum(np.linalg.norm(raw, axis=-1, keepdims=True), 1e-12)


class Histories:
    """Store a history once when many displayed candidates share its prefix."""

    def __init__(self):
        self.rows = {key: [] for key in ("hvec", "hcat", "htype", "hsource", "hlen")}

    def append(self, vec, cat, typ, source):
        length = len(cat)
        if not (0 <= length <= WINDOW and length == len(typ) == len(source) == len(vec)):
            raise ValueError("Misaligned Avito history fields")
        result = len(self.rows["hlen"])
        for key, data, dtype in (
            ("hvec", vec, np.int8), ("hcat", cat, np.int32),
            ("htype", typ, np.int32), ("hsource", source, np.int32),
        ):
            pad = np.zeros((WINDOW, *data.shape[1:]), dtype=dtype)
            pad[:length] = data
            self.rows[key].append(pad)
        self.rows["hlen"].append(length)
        return result

    def arrays(self, indices=None):
        return {
            key: np.asarray(values) if indices is None else np.asarray([values[i] for i in indices])
            for key, values in self.rows.items()
        }


def read_production(shards, val_paths, store, modulus):
    held_users = (
        pl.scan_parquet(val_paths)
        .filter((pl.col("timestamp") > FIT_END) & (pl.col("user_id") > 0))
        .select("user_id").unique().collect()
    )
    feed_rows = (
        pl.scan_parquet(shards)
        .filter((pl.col("feed_id") % modulus == 0) & (pl.col("user_id") > 0))
        .select("feed_id", "timestamp", "user_id", *HISTORY)
        .join(held_users.lazy(), on="user_id", how="anti")
        .sort("timestamp", "feed_id").unique("user_id", keep="first", maintain_order=True).collect()
    )
    print("Sampled production histories", len(feed_rows), flush=True)
    rows, query_vectors, strata = [], [], []
    history = Histories()
    for _, timestamp, user, *cols in feed_rows.iter_rows():
        if timestamp < P_END and user % 7 < 5:
            split = 0
        elif timestamp >= HOLD_START and user % 7 >= 5:
            split = 1
        else:
            continue
        items, indices, cats, marks, sources = (np.asarray(v, dtype=np.int64) for v in cols)
        oldest = {item: i for i, item in enumerate(items) if item > 0}
        vec = lookup(store, indices[:max(ANCHORS) + WINDOW + 1])
        unit = normalize(vec)
        for i in ANCHORS:
            if i + 16 >= len(items) or oldest.get(items[i]) != i:
                continue
            if cats[i] <= 0 or marks[i] <= 0 or not vec[i].any():
                continue
            # Histories are newest first. Strictly larger indices precede the query event.
            past = slice(i + 1, i + 1 + WINDOW)
            known = marks[past] > 0
            hv = vec[past]
            if known.sum() < 8 or hv.any(axis=1).sum() < 8:
                continue
            valid = (items[past] > 0) & hv.any(axis=1)
            cosine = (unit[i:i + 1] @ unit[past].T)[0]
            nearest = cosine[valid].max() if valid.any() else 0.
            history_bin = int(np.floor(4 * (marks[past] > 1).sum() / known.sum()))
            cosine_bin = int(np.clip(np.floor(5 * nearest), -5, 5))
            strata.append((timestamp // 86400, cats[i], cosine_bin, history_bin))
            history.append(hv, cats[past], marks[past], sources[past])
            rows.append((cats[i], user, items[i], int(marks[i] > 1), split))
            query_vectors.append(vec[i].copy())
    table = np.asarray(rows, dtype=np.int64)
    qc, user, item, label, split = table.T
    fit = split == 0
    keep = fit | ~np.isin(item, item[fit])
    selected = np.flatnonzero(keep)
    if np.intersect1d(user[fit], user[keep & ~fit]).size or np.intersect1d(user[fit], held_users["user_id"]).size:
        raise ValueError("User leakage in production inputs")
    return {
        "qvec": np.asarray(query_vectors)[keep], "qcat": qc[keep].astype(np.int32),
        "user": user[keep], "item_id": item[keep], "label": label[keep].astype(np.uint8),
        "split": split[keep].astype(np.uint8), "strata": np.asarray(strata, dtype=np.int32)[keep],
        "hidx": np.arange(len(selected), dtype=np.int32), **history.arrays(selected),
    }


def read_randomized(paths, store):
    frame = (
        pl.scan_parquet(paths).filter(pl.col("item_id").list.len().is_between(5, 50))
        .select("feed_id", "timestamp", "item_id", "item_id__embedding_idx", "category_id",
                *(pl.col(name).list.head(WINDOW) for name in HISTORY))
        .sort("feed_id").collect()
    )
    early = frame["timestamp"].is_between(FIT_END + 1, TUNE_END).sum()
    late = (frame["timestamp"] > TUNE_END).sum()
    if (early, late) != (844, 2015) or frame["feed_id"].n_unique() != len(frame):
        raise ValueError(f"Mismatch in randomized short-feed roster ({early}, {late})")
    history = Histories()
    out = {key: [] for key in ("feed_id", "item_id", "qcat", "qvec", "hidx", "supported")}
    for fid, _, *cols in frame.iter_rows():
        item, qidx, cat, hi, hidx, hcat, htype, hsource = (np.asarray(v, dtype=np.int64) for v in cols)
        hvec = lookup(store, hidx)
        hid = history.append(hvec, hcat, htype, hsource)
        order = np.argsort(item)
        item, cat, qidx = item[order], cat[order], qidx[order]
        if np.any(item[1:] == item[:-1]):
            raise ValueError(f"Repeated candidate in feed {fid}")
        qvec = lookup(store, qidx)
        enough = (htype > 0).sum() >= 8 and hvec.any(axis=1).sum() >= 8
        support = (item > 0) & (cat > 0) & qvec.any(axis=1) & ~np.isin(item, hi) & enough
        out["feed_id"].append(np.full(len(item), fid, dtype=np.int64))
        out["item_id"].append(item)
        out["qcat"].append(cat.astype(np.int32))
        out["qvec"].append(qvec)
        out["hidx"].append(np.full(len(item), hid, dtype=np.int32))
        out["supported"].append(support)
    return {**{key: np.concatenate(values) for key, values in out.items()}, **history.arrays()}


def write_npz(path, data):
    working = path.with_suffix(".partial")
    with working.open("wb") as output:
        np.savez_compressed(output, **data)
    working.replace(path)
    with path.open("rb") as src:
        checksum = hashlib.file_digest(src, "sha256").hexdigest()
    print("Prepared", path, path.stat().st_size, checksum, flush=True)
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": checksum,
            "arrays": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in data.items()}}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--inventory", type=Path, default=INVENTORY)
    cli.add_argument("--val", type=Path, default=VAL)
    cli.add_argument("--p-store", type=Path, default=P_STORE)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    p_shards = [row["path"] for row in json.loads(args.inventory.read_text()).values()]
    v_paths = sorted((args.val / "impressions").glob("*.parquet"))
    if len(p_shards) != 62 or not v_paths:
        raise ValueError("Missing production inventory or randomized shards")
    p = read_production(p_shards, v_paths, vectors(args.p_store), 13)
    count = np.bincount(p["split"])
    if tuple(count) != (55_823, 10_326):
        raise ValueError(f"Production roster differs from archived pilot: {count}")
    manifest = {"production": write_npz(args.output / "production.npz", p),
                "p_fit_held_examples": count.tolist(), "p_modulus": 13, "production_shards": 62,
                "p_fit_end_exclusive": P_END, "p_hold_start_inclusive": HOLD_START,
                "r_fit_end_inclusive": FIT_END, "r_early_end_inclusive": TUNE_END}
    del p
    r = read_randomized(v_paths, vectors(args.val / "data.memmap"))
    manifest.update(randomized=write_npz(args.output / "randomized.npz", r),
                    r_early_feeds=844, r_late_feeds=2015, r_supported=int(r["supported"].sum()),
                    r_short_feeds=len(r["hlen"]))
    (args.output / "data-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()

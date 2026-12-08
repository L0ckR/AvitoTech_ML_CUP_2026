"""Aligned residual-quantizer and matched-hash sidecars for the base FeedData."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset

from neural_data import collate_feeds
try:
    from quantize import encode
except ModuleNotFoundError as err:
    if err.name != "quantize":
        raise
    from research.semantic_ids_20261118.quantize import encode


@dataclass(frozen=True)
class Assets:
    books: tuple
    cdf: np.ndarray
    hash_seed: int


def load_assets(path):
    with np.load(path, allow_pickle=False) as archive:
        first, second = archive["first"], archive["second"]
        cdf, seed = archive["cdf"], int(archive["hash_seed"].item())
    if (first.shape != (64,128) or second.shape != first.shape
            or any(x.dtype != np.float32 or not np.isfinite(x).all() for x in (first,second))):
        raise ValueError("Invalid frozen semantic codebook")
    if (cdf.shape != (129,4096) or cdf.dtype != np.uint32 or np.any(cdf[:,1:] < cdf[:,:-1])
            or cdf[-1,-1] < 65536 or not np.array_equal(cdf[:-1].sum(axis=0),cdf[-1])):
        raise ValueError("Invalid training prefix CDF; row 128 must pool all supplied categories")
    return Assets((first,second),cdf,seed)


def hashes(ids,seed):
    """SplitMix64, using fixed-width unsigned arithmetic for a stable mapping across splits."""
    z = ids.astype(np.uint64) + np.uint64(seed) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def codes_for(vectors, item_ids, categories, arm, assets):
    """Hash controls are stable for (listing, category), including across vector updates.

    When a listing is recategorized the same hash draw uses the new category's
    CDF. Unobserved categories use the pooled production CDF. Nonpositive IDs
    and missing vectors receive the shared -1 missing-value code.
    """
    vectors = np.asarray(vectors)
    item_ids, categories = np.asarray(item_ids), np.asarray(categories)
    if vectors.shape != (len(item_ids),128) or categories.shape != item_ids.shape:
        raise ValueError("Unaligned item IDs, categories and 128-dimensional vectors")
    if len(categories) and (categories.min() < 0 or categories.max() >= 128):
        raise ValueError("Invalid category code")
    if arm == "semantic":
        out = encode(vectors,assets.books)
        out[item_ids <= 0] = -1
        return out
    if arm not in ("hash","random","random_control","control"):
        raise ValueError(f"Unknown SID arm {arm!r}")
    out = np.full((len(item_ids),2),-1,np.int16)
    for i in range(0,len(item_ids),65536):
        sl = slice(i,i+65536)
        valid = (item_ids[sl] > 0) & vectors[sl].any(axis=1)
        category = categories[sl]
        mixed = hashes(item_ids[sl],assets.hash_seed)
        for cat in np.unique(category[valid]):
            rows = np.flatnonzero(valid & (category == cat))
            cdf = assets.cdf[cat]
            if cdf[-1] == 0:
                cdf = assets.cdf[-1]
            selected = np.searchsorted(cdf, mixed[rows] % np.uint64(cdf[-1]), side="right")
            out[i+rows,0], out[i+rows,1] = selected // 64, selected % 64
    return out


def source_files(files):
    if isinstance(files,(str,Path)):
        path = Path(files)
        if path.is_dir():
            directory = path / "impressions" if (path / "impressions").is_dir() else path
            return sorted(directory.glob("*.parquet"))
        return [path]
    return sorted(map(Path,files))


def identifiers(data,files):
    paths = source_files(files)
    if not paths:
        raise ValueError("Missing source impression files for SID sidecars")
    history = ["history__item_id","history__category_id"]
    cols = ["feed_id","timestamp","item_id","category_id",*history]
    if data.positions is not None:
        cols.append("pos")
    raw = (pl.scan_parquet(paths).select(cols)
           .join(data.feeds.lazy().select("feed_id"), on="feed_id",how="semi").sort("timestamp","feed_id")
           .with_columns(pl.col(history).list.head(data.history_limit)).collect())
    if not raw.select("timestamp","feed_id").equals(data.feeds.select("timestamp","feed_id")):
        raise ValueError("Raw sources and FeedData contain different feeds or timestamps")
    def check_lengths(name,offsets):
        actual = raw[name].list.len().to_numpy()
        if not np.array_equal(actual,np.diff(offsets)):
            raise ValueError(f"Different sequence lengths in {name}")
    check_lengths("item_id",data.offsets)
    for k in history:
        check_lengths(k,data.history_offsets)
    cand = raw.select("feed_id","item_id","category_id",*(["pos"] if data.positions is not None else []))
    cand = cand.explode(*[col for col in cand.columns if col!="feed_id"])
    if (not cand.select("feed_id","item_id").equals(data.keys)
            or not np.array_equal(cand["category_id"],data.category.numpy())
            or (data.positions is not None and not np.array_equal(cand["pos"],data.positions.numpy()))):
        raise ValueError("Raw candidates or production positions differ from FeedData order")
    hist = raw.filter(pl.col(history[0]).list.len()>0).select(history).explode(history)
    if not np.array_equal(hist[history[1]],data.history_codes["category"].numpy()):
        raise ValueError("Raw history categories differ from FeedData order")
    return data.keys["item_id"].to_numpy(),hist[history[0]].to_numpy()


class Sidecar(Dataset):
    def __init__(self,data,candidate,history):
        self.data = data
        self.candidate_sid = torch.from_numpy(candidate)
        self.history_sid = torch.from_numpy(history)

    def __getattr__(self,name):
        if name == "data":
            raise AttributeError(name)
        return getattr(self.data,name)

    def __len__(self):
        return len(self.data)

    def __getitem__(self,idx):
        if idx < 0:
            idx += len(self)
        row = self.data[idx]
        start, end = self.offsets[idx:idx+2]
        row["candidate_sid"] = self.candidate_sid[start:end].long()
        start, end = self.history_offsets[idx:idx+2]
        row["history_sid"] = self.history_sid[start:end].long()
        return row


def wrap_sid_data(data,arm,assets,files):
    """Use precisely the raw files/rows passed to FeedData (a subset via limit is supported)."""
    cand_id,hist_id = identifiers(data,files)
    candidate = codes_for(data.items.numpy(),cand_id,data.category.numpy(),arm,assets)
    history = codes_for(data.history_items.numpy(),hist_id,data.history_codes["category"].numpy(),arm,assets)
    return Sidecar(data,candidate,history)


def sid_collate(feeds):
    batch = collate_feeds(feeds)
    for prefix in ("candidate","history"):
        batch[f"{prefix}_sid"].masked_fill_(batch[f"{prefix}_padding"][...,None],-1)
    return batch

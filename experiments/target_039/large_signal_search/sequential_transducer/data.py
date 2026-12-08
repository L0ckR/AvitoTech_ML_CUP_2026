"""Memory-mapped full, original slates and latest 128 recorded events."""

from pathlib import Path

import numpy as np

ROOT = Path("/tmp/avito-sequential-transducer")
RAW = {
    "train": Path("/tmp/avito-ml-cup-2026/neural-raw/train"),
    "val": Path("/tmp/avito-model-plan/real_val"),
    "test": Path("/tmp/avito-ml-cup-2026/neural-raw/test"),
}
HISTORY = ("hidx", "hid", "hcat", "htype", "hsource")
CANDIDATES = ("idx", "iid", "cat", "pos", "target", "pos_cell")
META = ("feed", "uid", "timestamp", "size", "hlen", "offset", "user")
NEGATIVE = {"hidx", "idx", "pos", "target"}


def vectors(split):
    from ..market.graph import embeddings

    return embeddings(RAW[split])


def parts(split):
    """Numbers of atomically finished official shards, in numerical order."""
    if split not in RAW:
        raise ValueError(split)
    return sorted(
        int(p.name) for p in (ROOT / split).glob("[0-9][0-9][0-9]") if p.is_dir()
    )


class Shard:
    """Local index in an official shard. Candidate rows retain raw occurrence order.

    On disk rank2 stores exact twice-average-ranks and hlen distinguishes absence
    from genuine history entries with unobserved vectors. batch() returns ranks / n.
    """

    def __init__(self, split, part):
        self.split, self.part = split, int(part)
        self._open(ROOT / split / f"{self.part:03d}")

    def _open(self, path):
        self.path = path
        for name in META + HISTORY + CANDIDATES + ("x", "rank2"):
            setattr(self, name, np.load(self.path / (name + ".npy"), mmap_mode="r"))

    def __len__(self):
        return len(self.feed)

    def batch(self, ids):
        ids = np.asarray(ids)
        if (
            ids.dtype.kind not in "iu"
            or ids.ndim != 1
            or len(ids) == 0
            or ids.min() < 0
            or ids.max() >= len(self)
        ):
            raise ValueError("Expected a nonempty vector of local feed indices")
        ids = ids.astype(np.int64, copy=False)
        out = {
            name: getattr(self, name)[ids]
            for name in ("feed", "uid", "timestamp", "size", "hlen", "user")
        }
        sz = out["size"].astype("i4")
        h = out["hlen"].astype("i4")
        end = int(sz.max())
        hwidth = int(h.max())
        out["pad"] = np.arange(end)[None, :] >= sz[:, None]
        out["hpad"] = np.arange(hwidth)[None, :] >= h[:, None]
        for name in HISTORY:
            out[name] = getattr(self, name)[ids, :hwidth]
        take = self.offset[ids, None] + np.arange(end)
        # Padded rows can point past the shard, clip first and overwrite them below.
        take = np.minimum(take, len(self.iid) - 1)
        for name in CANDIDATES:
            x = getattr(self, name)[take]
            x[out["pad"]] = -1 if name in NEGATIVE else 0
            out[name] = x
        out["x"] = self.x[take]
        out["x"][out["pad"]] = 0.0
        out["rank"] = self.rank2[take].astype("f4") / (
            2 * sz[:, None, None].astype("f4")
        )
        out["rank"][out["pad"]] = 0.0
        return out

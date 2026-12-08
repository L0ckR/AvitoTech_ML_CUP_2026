"""Length-bucketed batches of complete slates from a single device-resident shard."""

import numpy as np
import torch

from .data import NEGATIVE


def _indices(shard, ids):
    if isinstance(ids, torch.Tensor):
        ids = ids.detach().cpu().numpy()
    ids = np.asarray(ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
        raise ValueError("Expected one-dimensional local integer indices")
    if ids.size and (ids.min() < 0 or ids.max() >= len(shard)):
        raise ValueError("Local feed index outside the shard")
    return np.ascontiguousarray(ids, dtype=np.int64)


class GPUBlock:
    """Store model inputs once. IDs for output alignment stay in the original CPU shard."""

    histories = ("hidx", "hcat", "htype", "hsource")
    candidates = ("idx", "cat", "pos", "target", "pos_cell")

    def __init__(self, shard, device):
        self.shard = shard
        self.device = torch.device(device)
        fields = self.histories + self.candidates + ("user", "size", "hlen", "offset", "x", "rank2")
        self.tensors = {}
        for name in fields:
            array = getattr(shard, name)
            # Torch kernels cannot gather uint16. All arithmetic below uses the full range.
            dtype = torch.int32 if array.dtype == np.uint16 else None
            self.tensors[name] = torch.tensor(array, device=self.device, dtype=dtype)
        span = max(shard.hidx.shape[1], int(shard.size.max()))
        self.slots = torch.arange(span, device=self.device, dtype=torch.long)

    def batch(self, local_ids):
        ids = _indices(self.shard, local_ids)
        if not ids.size:
            raise ValueError("Expected at least one local feed index")
        # Obtain dimensions on the host without synchronizing the GPU.
        width = int(self.shard.size[ids].max())
        history_width = int(self.shard.hlen[ids].max())
        ix = torch.as_tensor(ids, device=self.device)
        arrays = self.tensors
        size = arrays["size"][ix]
        slots = self.slots[:width]
        pad = slots[None, :] >= size[:, None]
        hslots = self.slots[:history_width]
        hlen = arrays["hlen"][ix]
        result = dict(ids=ix, user=arrays["user"][ix], size=size, hlen=hlen,
                      pad=pad, hpad=hslots[None, :] >= hlen[:, None])
        for name in self.histories:
            result[name] = arrays[name][ix, :history_width]

        # Positions masked in this batch read row zero and get the field-specific sentinel.
        rows = (arrays["offset"][ix, None] + slots[None, :]).masked_fill_(pad, 0)
        for name in self.candidates:
            value = arrays[name][rows].masked_fill_(pad, -1 if name in NEGATIVE else 0)
            result[name] = value.to(torch.uint16) if name == "pos_cell" else value
        result["x"] = arrays["x"][rows].masked_fill_(pad[..., None], 0)
        result["rank"] = (arrays["rank2"][rows].float() / (2 * size.float()[:, None, None])).masked_fill_(
            pad[..., None], 0)
        return result


def batches(shard, ids, max_batch, rng, shuffle):
    """Yield every requested local ID once, with bounded variation in slate length."""
    if max_batch < 1:
        raise ValueError("max_batch must be positive")
    ids = _indices(shard, ids)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Expected distinct local feed indices")
    if not len(ids):
        return
    if shuffle:
        ids = rng.permutation(ids)
    lengths = np.asarray(shard.size[ids], dtype=np.int64)
    # Width 16 up to 64 candidates, then width 32.
    bucket = np.where(lengths <= 64, (lengths - 1) // 16, 4 + (lengths - 65) // 32)
    order = np.argsort(bucket, kind="stable")
    grouping = np.split(ids[order], np.flatnonzero(np.diff(bucket[order])) + 1)
    result = [group[j:j + max_batch] for group in grouping for j in range(0, len(group), max_batch)]
    if shuffle:
        rng.shuffle(result)
    yield from result

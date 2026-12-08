"""Use the upstream ranker's native batch planner with host-resident train rows."""
from functools import lru_cache
import mmap
import os
from pathlib import Path
import time

import numpy as np
import torch
from avito_ranker.data import loader
from avito_ranker.data.flatten import has_flat, read_feeds, read_flat, read_item_embeddings
from avito_ranker.features.store import load_input
from avito_ranker.model.config import MAX_HISTORY, load_recipe

from .encoder_memory import HostArray, resident_values
from . import ranker_pack


class HostColumns:
    """Gather the same row of every column; apply the upstream column transforms before fp16 rounding."""
    def __init__(self, arrays, device, columns=None):
        self.arrays = arrays
        self.device = device
        self.columns = columns
        self.shape = (len(arrays[0]), len(arrays))
        if any(len(a) != self.shape[0] for a in arrays):
            raise ValueError("Misaligned candidate inputs")

    def __getitem__(self, index):
        rows = index.cpu().numpy()
        if self.columns is None:
            values = np.stack([a[rows] for a in self.arrays], axis=-1)
        else:
            values = np.stack([c.scale(a[rows]) for c, a in zip(self.columns, self.arrays, strict=True)], axis=-1)
            values = values.astype(np.float16)
        return torch.from_numpy(values).to(self.device)


def pack_ram_inputs(arrays, columns):
    """Interleave just this view's scaled FP16 inputs; keep the matrix anonymous and reusable."""
    n = len(arrays[0])
    if len(arrays) != len(columns) or any(a.shape != (n,) for a in arrays):
        raise ValueError("The source candidate inputs must share one row axis")
    matrix = np.empty((n, len(columns)), dtype=np.float16)
    started = time.monotonic()
    print(f"Packing {n:,} candidate rows x {len(columns)} FP16 inputs in "
          f"{matrix.nbytes / 2**30:.2f} GiB host RAM", flush=True)
    for start in range(0, n, 262144):
        span = slice(start, min(start + 262144, n))
        matrix[span] = ranker_pack.transform(arrays, columns, span)
    print(f"Packed candidate inputs in {time.monotonic() - started:.1f}s", flush=True)
    return matrix


def drop_source_cache(arrays):
    """Release only this process's read-only source mappings after their packed replacement exists."""
    advised = set()
    for array in arrays:
        if not isinstance(array, np.memmap) or array.mode != "r":
            continue
        path = Path(array.filename)
        if path in advised:
            continue
        try:
            array._mmap.madvise(mmap.MADV_DONTNEED)
            with path.open("rb") as stream:
                os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except (AttributeError, OSError) as exc:
            print(f"Source page-cache advice unavailable for {path.name}: {exc}", flush=True)
            continue
        advised.add(path)
    print(f"Advised release of {len(advised)} packed source files from the OS page cache", flush=True)


def input_columns(split, columns, device):
    packed = ranker_pack.view_if_ready(split, columns, device)
    if packed is not None:
        return packed
    arrays = [load_input(split, c.file) for c in columns]
    if split == "train" and os.environ.get("AVITO_RANKER_RAM_INPUTS") == "1":
        matrix = pack_ram_inputs(arrays, columns)
        if os.environ.get("AVITO_RANKER_DROP_SOURCE_CACHE") == "1":
            drop_source_cache(arrays)
        return HostArray(matrix, device)
    return HostColumns(arrays, device, columns)


@lru_cache(maxsize=1)
def resident_item_table(split):
    source = read_item_embeddings(split)
    return resident_values(Path(source.filename), source.shape, source.dtype, source.offset)


@lru_cache(maxsize=18)
def resident_field(split,name):
    source=read_flat(split,name)
    return resident_values(Path(source.filename),source.shape,source.dtype,source.offset)


def keep_train_rows(split):
    return split=="train" and "AVITO_RANKER_STATIC" not in os.environ and ranker_pack.locations(split)[1].is_file()


def host_split(split, view, device, max_history=MAX_HISTORY, *, resident=None):
    if isinstance(view, str):
        view = load_recipe(view).view
    device = torch.device(device)
    feeds = read_feeds(split)
    sizes = feeds["M"].to_numpy().astype(np.int64)
    lengths = feeds["H"].to_numpy().astype(np.int64)
    offsets = feeds["cand_off"].to_numpy().astype(np.int64)
    users = feeds["user_id"].to_numpy()
    if resident is None:
        resident=keep_train_rows(split)
    read = resident_field if resident else read_flat
    def small(values):
        return torch.from_numpy(np.array(values, copy=True, order="C")).to(device)
    def mapped(name):
        return HostArray(read(split, name), device)
    target = read(split, "cand_target") if has_flat(split, "cand_target") else None
    items = resident_item_table(split) if resident else read_item_embeddings(split)
    inputs = input_columns(split, view.columns, device) if view.columns else None
    split_type, extra = loader.SplitTensors, {}
    history_offsets = feeds["hist_off"].to_numpy().astype(np.int64)
    if (split == "train" and os.environ.get("AVITO_RANKER_HOST_GATHER") == "1"
            and isinstance(inputs, HostArray)):
        from .ranker_host_gather import HostGatherSplit
        split_type, extra = HostGatherSplit, {"cpu_history_offsets": history_offsets}
        print("Using host-side row indices and one raw transfer per training batch", flush=True)
    return split_type(
        name=split, view=view, device=device, max_history=max_history,
        feed_sizes=sizes, history_lengths=lengths, candidate_offsets=offsets,
        user_ids=users, targets=None if target is None else target.astype(np.float32),
        feed_size=small(sizes), history_length=small(lengths), candidate_offset=small(offsets),
        history_offset=small(history_offsets),
        user_embedding=mapped("user_emb"), is_anonymous=small(users == 0),
        candidate_embedding_row=mapped("cand_emb_idx"), candidate_category=mapped("cand_category_id"),
        candidate_numeric=HostColumns([read(split, f"cand_f{k}") for k in range(1, 6)], device),
        candidate_target=None if target is None else HostArray(target, device),
        candidate_position=mapped("cand_pos") if has_flat(split, "cand_pos") else None,
        history_embedding_row=mapped("hist_emb_idx"), history_category=mapped("hist_category_id"),
        history_event_type=mapped("hist_event_type"), history_event_source=mapped("hist_event_source"),
        item_table=HostArray(items, device),
        inputs=inputs, **extra,
    )


def load_split(split, view, device="cuda", max_history=MAX_HISTORY):
    if split == "train" or "AVITO_RANKER_BLOCKS" in os.environ:
        return host_split(split, view, device, max_history)
    return loader.load_split(split, view, device, max_history)

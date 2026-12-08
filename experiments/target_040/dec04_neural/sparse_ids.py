"""Align frequent source-graph item IDs to the compact history and flat evaluation tables."""

import os
from pathlib import Path

import numpy as np
import torch
from avito_ranker.data.flatten import read_flat, rows_of_feeds

from ..fdx_pilot.large_subset import feed_chunks


class SparseIds:
    def __init__(self, panel, minimum):
        graph = Path(
            os.environ.get(
                "AVITO_COLLAB_CACHE",
                "/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec04_signal_cache/collaborative",
            )
        )
        if not np.isin(np.load(graph / "fit-fidx.npy"), panel).all():
            raise ValueError(
                "ID frequencies were computed outside the permitted training panel"
            )
        with np.load(graph / "basis.npz") as basis:
            ids, counts = basis["ids"], basis["frequency"]
        warm = counts >= minimum
        self.ids = ids[warm]
        self.frequency = np.r_[1, counts[warm]].astype("f4")
        self.mapping = np.zeros(int(ids[-1]) + 1, dtype="i4")
        self.mapping[self.ids] = np.arange(1, len(self.ids) + 1, dtype="i4")

    def encode(self, ids):
        known = (ids >= 0) & (ids < len(self.mapping))
        return np.where(known, self.mapping[ids.clip(0, len(self.mapping) - 1)], 0)

    def compact_train_history(self, table, feeds, data):
        selected = table[feeds]
        original = selected["hist_off"].to_numpy()
        stored = np.maximum(1, data.history_lengths)
        compact_offsets = np.r_[0, np.cumsum(stored)]
        raw = read_flat("train", "hist_item_id")
        out = np.empty(compact_offsets[-1], dtype="i4")
        for lo, hi in feed_chunks(feeds):
            rows = rows_of_feeds(original[lo:hi], stored[lo:hi])
            out[compact_offsets[lo] : compact_offsets[hi]] = self.encode(
                raw[rows.clip(max=len(raw) - 1)]
            )
        return torch.from_numpy(out).to(data.device)

    def eval_rows(self, split, device):
        return tuple(
            torch.from_numpy(self.encode(read_flat(split, field))).to(device)
            for field in ("hist_item_id", "cand_item_id")
        )

    @staticmethod
    def attach_batch(data, batch, history, candidates):
        slots = torch.arange(batch.history_mask.shape[1], device=batch.device)
        start = data.history_offset[batch.feed_index, None]
        rows = torch.where(batch.history_mask, start + slots[None], start).clamp_max(
            len(history) - 1
        )
        batch.history_sid = history[rows].long() * batch.history_mask
        batch.candidate_sid = (
            candidates[batch.candidate_row].long() * batch.candidate_mask
        )

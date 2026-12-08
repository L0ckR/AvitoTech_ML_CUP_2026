"""Read ID factors with a train-content projection for missing listings."""

import argparse

import numpy as np
import polars as pl
from .competition import FLAT, load, normalized
from .collaborative import DISK, regress_input, D
from .semantic import bank, rows

BASIC = ("candidate_support", "log_graph_support", "best_history_support")
AGG = (
    "max",
    "top3",
    "recent_top",
    "weighted_mean",
    "strong_max",
    "session_mean",
    "peak_tail",
    "top3_tail",
    "momentum",
)


def unit(x):
    n = np.sqrt(np.einsum("ij,ij->i", x, x))
    return x / np.maximum(n[:, None], 1.0e-7)


class Projector:
    def __init__(self):
        bundle = np.load(DISK / "basis.npz")
        self.hot = bundle["ids"]
        self.freq = bundle["frequency"]
        self.vec = np.load(DISK / "latent.npy", mmap_mode="r")
        self.fit = np.load(DISK / "cold.npz")
        self.w = self.fit["weights"]
        self.r = self.fit["random"]
        self.hot_lut = np.full(int(self.hot[-1]) + 1, -1, "i4")
        self.hot_lut[self.hot] = np.arange(len(self.hot), dtype="i4")

    def lookup(self, ids):
        row = self.hot_lut[np.clip(ids, 0, len(self.hot_lut) - 1)].copy()
        row[(ids < 0) | (ids >= len(self.hot_lut))] = -1
        return row

    def project(self, x, categories):
        projected = np.zeros((len(x), D), "f4")
        phi = regress_input(x, self.r)
        for c in np.unique(categories):
            sel = np.flatnonzero(categories == c)
            projected[sel] = phi[sel] @ self.w[c]
        return unit(projected)

    def vectors(self, ids, categories, embids, emb, *, cold_only=False):
        n = len(ids)
        x = normalized(emb[np.maximum(embids, 0)])
        x[embids < 0] = 0
        projected = self.project(x, categories)
        rows = self.lookup(ids)
        good = rows >= 0
        freq = np.zeros(n, "f4")
        freq[good] = self.freq[rows[good]]
        if cold_only:
            return projected, freq
        al = np.sqrt(freq[good] / (freq[good] + 18)).astype("f4")
        al[embids[good] < 0] = 1
        mixed = projected.copy()
        mixed[good] = unit(
            (1 - al[:, None]) * projected[good]
            + al[:, None] * self.vec[rows[good]].astype("f4")
        )
        return projected, mixed, freq


def features(cand, hist, types):
    m = len(cand)
    arr = np.zeros((m, len(AGG)), "f4")
    if len(hist) == 0:
        return arr
    sim = cand @ hist.T
    tail = unit(cand[:, 12:]) @ unit(hist[:, 12:]).T
    k = min(3, len(hist))
    arr[:, 0] = sim.max(1)
    arr[:, 1] = np.partition(sim, -k, axis=1)[:, -k:].mean(1)
    arr[:, 2] = sim[:, :16].max(1)
    age = np.exp(-np.arange(len(hist)) / 40).astype("f4")
    arr[:, 3] = sim @ (age / age.sum())
    sel = types != 1
    arr[:, 4] = sim[:, sel].max(1) if sel.any() else arr[:, 0]
    arr[:, 5] = sim[:, :6].mean(1)
    arr[:, 6] = tail.max(1)
    arr[:, 7] = np.partition(tail, -k, axis=1)[:, -k:].mean(1)
    arr[:, 8] = sim[:, :4].mean(1) - (
        sim[:, 16:64].mean(1) if len(hist) > 16 else sim.mean(1)
    )
    return arr


def extract(split, ids=None, destination=None, *, projector=None):
    proj = Projector() if projector is None else projector
    tab = pl.read_parquet(FLAT / split / "feeds.parquet")
    if ids is not None:
        tab=tab[ids]
    n, h, co, ho = [tab[f].to_numpy() for f in ("M", "H", "cand_off", "hist_off")]
    ci, cc, ce, hi, hc, he, ht = [
        load(split, f)
        for f in (
            "cand_item_id",
            "cand_category_id",
            "cand_emb_idx",
            "hist_item_id",
            "hist_category_id",
            "hist_emb_idx",
            "hist_event_type",
        )
    ]
    emb = bank(split)
    output = destination if destination is not None else DISK / (split + "-graph.npy")
    compact_off=np.cumsum(n,dtype="i8")-n
    temp=output.with_suffix(".temp.npy")
    arr = np.lib.format.open_memmap(
        temp, mode="w+", dtype="f2" if ids is not None else "f4", shape=(int(n.sum()), len(BASIC) + 2 * len(AGG))
    )
    for i in range(0, len(n), 256):
        fs = slice(i, i + 256)
        cand = rows(co[fs], n[fs])
        history = rows(ho[fs], h[fs])
        both = np.r_[ci[cand], hi[history]]
        cats = np.r_[cc[cand], hc[history]]
        ei = np.r_[ce[cand], he[history]]
        # Shared IDs have consistent content within one split. Largest emb index retains observed content.
        uq, inv = np.unique(both, return_inverse=True)
        emb_index = np.full(len(uq), -1, "i4")
        np.maximum.at(emb_index, inv, ei)
        unique_category = np.zeros(len(uq), "i1")
        unique_category[inv] = cats
        pred, mixed, frequency = proj.vectors(uq, unique_category, emb_index, emb)
        ic = inv[: len(cand)]
        ih = inv[len(cand) :]
        cand_first = 0
        hist_first = 0
        for k in range(i, min(i + 256, len(n))):
            ccodes = ic[cand_first : cand_first + n[k]]
            hist_codes = ih[hist_first : hist_first + h[k]]
            absolute = ho[k]
            orig = hi[absolute : absolute + h[k]]
            _, first = np.unique(orig, return_index=True)
            first = np.sort(first[orig[first] > 0])
            t = ht[absolute + first]
            hist_codes = hist_codes[first]
            sl = slice(compact_off[k], compact_off[k] + n[k])
            arr[sl, 0] = frequency[ccodes] > 0
            arr[sl, 1] = np.log1p(frequency[ccodes])
            if len(hist_codes):
                degree = frequency[hist_codes] > 0
                arr[sl, 2] = (
                    (mixed[ccodes] @ mixed[hist_codes[degree]].T).max(1)
                    if degree.any()
                    else 0
                )
            arr[sl, len(BASIC) : len(BASIC) + len(AGG)] = features(
                pred[ccodes], pred[hist_codes], t
            )
            arr[sl, len(BASIC) + len(AGG) :] = features(
                mixed[ccodes], mixed[hist_codes], t
            )
            cand_first += n[k]
            hist_first += h[k]
        if i%16384==0: print(split,i,len(tab),flush=True)
    arr.flush()
    temp.replace(output)
    print(split, arr.shape, "warm candidate share", float(arr[:, 0].mean()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["val", "test"])
    extract(p.parse_args().split)

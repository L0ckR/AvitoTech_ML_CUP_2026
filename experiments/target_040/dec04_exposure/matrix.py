"""Sample whole source slates and build features available before a display."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from avito_ranker.data.flatten import read_item_embeddings

from ..fdx_pilot.train import training_indices

CACHE = Path(".cache/target040")
BLOCKS = CACHE / "reference-inputs/blocks"
FLAT = CACHE / "reference-inputs/flat"
OUT = Path("/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec04_exposure")
TYPES = [(1,), (2,), (3,), (4,), (5, 6, 7, 8, 9, 10)]
CONTEXT = [*range(38), *range(48, 56)]
SEMANTIC = ["item_norm", "user_dot_raw", "category", "session_depth", "closest_age",
            "best_minus_second", "newest_cos", "closest_in_category"]
for name in ("recent4", "recent16", "recent64", "all", "type1", "type2", "type3", "type4", "type5plus"):
    SEMANTIC += [name + "_peak", name + "_mean", name + "_logmeanexp"]


def select(feeds, count):
    eligible = training_indices(len(feeds), 630242, 20261202)[:630241]
    evaluation_users = np.unique(np.concatenate([
        pl.read_parquet(FLAT / s / "feeds.parquet", columns=["user_id"])["user_id"].to_numpy()
        for s in ("val", "test")]))
    eligible = eligible[~np.isin(feeds["user_id"].to_numpy()[eligible], evaluation_users[evaluation_users > 0])]
    with np.load(CACHE / "fdx16p20/artifacts/exploration/train_prandom.npz") as archive:
        assert np.array_equal(archive["fidx"], np.arange(len(feeds)))
        p = np.nan_to_num(archive["p_random"], nan=0.0)
    rng = np.random.default_rng(20261204)
    uniform = np.sort(rng.choice(eligible, count, replace=False))
    sizes = feeds["M"].to_numpy()
    strata = np.digitize(sizes, [15, 30, 50, 80, 120, 180, 240])
    adapted = []
    for group in np.unique(strata[uniform]):
        pool = eligible[strata[eligible] == group]
        weights = 0.06 + p[pool].astype("f8") ** 2
        n = (strata[uniform] == group).sum()
        adapted.append(rng.choice(pool, n, replace=False, p=weights / weights.sum()))
    adapted = np.sort(np.concatenate(adapted))
    joint = np.union1d(uniform, adapted)
    return joint, uniform, adapted, p


def vector_features(cand, hist, user, et, hc, cc, valid_c, valid_h):
    m = len(cand)
    x = np.zeros((m, len(SEMANTIC)), "f4")
    cn = np.linalg.norm(cand, axis=1)
    x[:, 0] = np.log1p(cn)
    x[:, 1] = (cand @ user) / 10000.
    x[:, 2] = cc
    x[:, 3] = np.log1p(len(hist))
    if not valid_h.any():
        return x
    age = np.flatnonzero(valid_h)
    hist = hist[age]
    hist /= np.maximum(np.linalg.norm(hist, axis=1, keepdims=True), 1e-6)
    cand /= np.maximum(cn[:, None], 1e-6)
    sim = cand @ hist.T
    where = np.argmax(sim, axis=1)
    x[:, 4] = np.log1p(age[where])
    if len(age) > 1:
        top = np.partition(sim, -2, axis=1)[:, -2:]
        x[:, 5] = top[:, 1] - top[:, 0]
    x[:, 6] = sim[:, 0]
    x[:, 7] = np.where(cc[:, None] == hc[age], sim, -1.0).max(axis=1)
    selections = [age < k for k in (4, 16, 64, 256)] + [np.isin(et[age], types) for types in TYPES]
    for j, mask in enumerate(selections):
        if mask.any():
            a = sim[:, mask]
            x[:, 8 + 3*j] = a.max(axis=1)
            x[:, 9 + 3*j] = a.mean(axis=1)
            x[:, 10 + 3*j] = np.log(np.exp(12.0*a).mean(axis=1)) / 12.0
    x[~valid_c, 4:] = 0
    return x


def build(split, count, panel=None, output=OUT):
    folder = output / split
    folder.mkdir(exist_ok=True, parents=True)
    table = pl.read_parquet(FLAT / split / "feeds.parquet")
    if split == "train":
        if panel is None:
            ids, uniform, adapted, p = select(table, count)
        else:
            with np.load(panel) as membership:
                rng = np.random.default_rng(20261204)
                source = membership["roster"]
                uniform, adapted = [np.sort(rng.choice(source[membership[k]], count, replace=False))
                                    for k in ("uniform", "adapted")]
                ids = np.union1d(uniform, adapted)
                p = np.zeros(len(table), dtype="f4")
                p[source] = membership["prob"]
    else:
        ids = np.arange(len(table))
    def flat(name):
        return np.load(FLAT / split / (name + ".npy"), mmap_mode="r")
    ci, cc, hi, hc, et, us = map(flat, ("cand_emb_idx", "cand_category_id", "hist_emb_idx",
                                        "hist_category_id", "hist_event_type", "user_emb"))
    bank = read_item_embeddings(split)
    y = flat("cand_target") if split != "test" else None
    pos = flat("cand_pos") if split == "train" else None
    co, n, ho, nh = [table[k].to_numpy() for k in ("cand_off", "M", "hist_off", "H")]
    starts = np.r_[0, np.cumsum(n[ids], dtype="i8")]
    names = json.loads((BLOCKS / split / ("complete-1539.json" if split=="train" else
            f"complete-{(len(table)+2047)//2048}.json")).read_text())["names"]
    feature_names = [names[i] for i in CONTEXT] + SEMANTIC
    x = np.lib.format.open_memmap(folder / "x.work.npy", mode="w+", dtype="f2", shape=(int(starts[-1]),len(feature_names)))
    labels = np.zeros(starts[-1], "u1")
    positions = np.zeros(starts[-1], "i2")
    for block in np.unique(ids // 2048):
        indexes = np.arange(*np.searchsorted(ids, [block*2048, (block+1)*2048]))
        with np.load(BLOCKS / split / f"{block:04d}.npz") as cache:
            ctx = cache["features"]
        for k in indexes:
            i = ids[k]
            dst = slice(starts[k],starts[k+1])
            cr = slice(co[i],co[i]+n[i])
            hr = slice(ho[i],ho[i]+nh[i])
            c, h = ci[cr], hi[hr]
            r = co[i]-co[block*2048]
            x[dst, :len(CONTEXT)] = ctx[r:r+n[i], CONTEXT]
            x[dst, len(CONTEXT):] = vector_features(bank[np.maximum(c,0)].astype("f4"), bank[np.maximum(h,0)].astype("f4"),
                       us[i].astype("f4"), et[hr],hc[hr],cc[cr], c>=0,h>=0)
            if y is not None:
                labels[dst] = y[cr]
            if pos is not None:
                positions[dst] = pos[cr]
        if indexes[-1] // 4096 != (indexes[0]-1)//4096:
            print(split, indexes[-1]+1,"/",len(ids), flush=True)
    del x
    (folder/"x.work.npy").replace(folder/"x.npy")
    meta = dict(ids=ids, starts=starts, labels=labels, positions=positions)
    if split=="train":
        meta.update(uniform=np.isin(ids,uniform), adapted=np.isin(ids,adapted), p=p[ids])
    np.savez(folder/"roster.npz", **meta)
    info = dict(feeds=len(ids), rows=int(starts[-1]), features=feature_names, sampler_seed=20261204,
               selected_fidx_sha256=hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest())
    (folder/"info.json").write_text(json.dumps(info,indent=2)+"\n")
    print(split,info["feeds"],info["rows"],flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("splits", nargs="+", choices=("train","val","test"))
    parser.add_argument("--feeds",type=int,default=32768)
    parser.add_argument("--panel",type=Path)
    parser.add_argument("--output",type=Path,default=OUT)
    opt=parser.parse_args()
    for split in opt.splits:
        build(split,opt.feeds,opt.panel,opt.output)

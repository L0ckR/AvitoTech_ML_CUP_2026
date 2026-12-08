"""Sample two causal future-item targets and materialize the short content sequences."""
import json
from pathlib import Path

import numpy as np

from .. import evaluate as ev, train
from ..population.build import arr
from ..v9_stream.gru501.pre2_window import corpus


HERE = Path(__file__).resolve().parent
WORK = train.WORK / "history-pretrain-content"
WIDTH = 32
SEED = 501
HEADS = ("fe", "new")


def future_positions(items, types, sources, prefix):
    seen = set(items[:prefix].tolist())
    fresh = next((j for j in range(prefix, len(items)) if items[j] not in seen), -1)
    opened = next((j for j in range(prefix, len(items))
                   if types[j] == 1 and sources[j] == 1 and items[j] not in seen), -1)
    return opened, fresh


def roster():
    with np.load(corpus.WORK / "roster.npz") as stored:
        limits = stored["limits"]
        window = stored["window"]
    known = np.load("/tmp/avito-production-budget-audit/excluded.npy")
    generator = np.random.default_rng(SEED)
    parts = np.sort(generator.choice(512, 48, replace=False))
    selection = {"fit": {}, "held": {}}
    seen = set()
    for split in selection:
        for part in parts:
            uid, ts, size = (arr("train", part, col) for col in ("uid", "timestamp", "hlen"))
            if split == "fit":
                rows = window[(window >= limits[part]) & (window < limits[part+1])] - limits[part]
                if not ((ts[rows] >= corpus.START) & (ts[rows] < corpus.END)).all():
                    raise ValueError("Window roster timestamps differ from the source")
            else:
                rows = np.flatnonzero((ts >= corpus.END) & (ts < corpus.END + 5*86400))
            rows = rows[(uid[rows] > 0) & (size[rows] >= 12) & ~np.isin(uid[rows], known)]
            chosen = []
            for loc in generator.permutation(rows):
                buyer = int(uid[loc])
                if buyer in seen:
                    continue
                seen.add(buyer)
                chosen.append(int(loc))
                if len(chosen) == (256 if split == "fit" else 48):
                    break
            selection[split][int(part)] = np.sort(chosen)
    return selection


def stage():
    WORK.mkdir(parents=True, exist_ok=True)
    plan = roster()
    bank = train.vectors("train")
    rng = np.random.default_rng(SEED)
    report = {}
    for split, by_part in plan.items():
        chunks = []
        for part, ids in by_part.items():
            shard = train.load_shard("train", part)
            examples = []
            for row in ids:
                length = int(shard.hlen[row])
                cols = [np.asarray(getattr(shard, c)[row, :length][::-1])
                        for c in ("hid", "hidx", "hcat", "htype", "hsource")]
                item, emb, cat, typ, src = cols
                cuts = rng.choice(np.arange(4, length-1), 2 if split == "fit" else 1, replace=False)
                for cut in cuts:
                    targets = future_positions(item, typ, src, cut)
                    if min(targets) < 0:
                        continue
                    positions = np.asarray(targets)
                    start = max(0, cut-WIDTH)
                    prefix = slice(start, cut)
                    idx = np.full(WIDTH+2, -1, dtype="i4")
                    meta = np.zeros((WIDTH+2, 3), dtype="u1")
                    idx[:cut-start] = emb[prefix]
                    idx[-2:] = emb[positions]
                    for j, values in enumerate((cat, typ, src)):
                        meta[:cut-start, j] = values[prefix]
                        meta[-2:, j] = values[positions]
                    examples.append((idx, meta, int(cut-start), item[positions], int(shard.uid[row]),
                                     int(shard.feed[row]), int(shard.timestamp[row])))
            if not examples:
                continue
            idx, meta, length, target, buyer, feed, stamp = map(np.asarray, zip(*examples))
            vectors = np.zeros((*idx.shape,128), "i1")
            present = idx >= 0
            vectors[present] = bank[idx[present]]
            chunks.append(dict(vector=vectors, meta=meta, length=length.astype("u1"),
                               target=target, buyer=buyer, feed=feed, stamp=stamp))
            if len(chunks) % 12 == 0:
                print(split, "staged", len(chunks), "shards", flush=True)
        package = {name:np.concatenate([chunk[name] for chunk in chunks]) for name in chunks[0]}
        destination = WORK / f"{split}.npz"
        with destination.with_suffix(".partial").open("wb") as handle:
            np.savez(handle, **package)
        destination.with_suffix(".partial").replace(destination)
        report[split] = dict(examples=len(package["buyer"]), buyers=len(np.unique(package["buyer"])),
                             feeds=len(np.unique(package["feed"])), shards=len(chunks),
                             timestamp=[int(package["stamp"].min()),int(package["stamp"].max())],
                             sha256=ev.sha(destination))
    with np.load(WORK/"fit.npz") as a, np.load(WORK/"held.npz") as b:
        if np.intersect1d(a["buyer"], b["buyer"]).size or a["stamp"].max() >= b["stamp"].min():
            raise ValueError("The historical cohorts overlap")
    ev.write_report(HERE/"data.json", dict(**report, window_receipt=ev.sha(corpus.HERE/"corpus.json"),
                    full_targets_audit="membership uses the complete observed prefix up to 256"))
    print(report, flush=True)


if __name__ == "__main__":
    stage()

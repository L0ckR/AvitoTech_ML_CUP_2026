"""Identify exact-vector gaps and gather source snapshots using the existing independent-buyer CSR banks."""

from pathlib import Path
import ctypes, json, subprocess
import numpy as np
import polars as pl
from ...exact_covisits.release.features import OUT, VAL, TEST, SHARED
from ...exact_covisits.recent.data import WORK as RECENT
from ...production_budget_audit.stage import INVENTORY

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-missing-history-context")
ROOT = HERE.parents[4]
C = [
    "history__item_id",
    "history__category_id",
    "history__event_type",
    "history__event_source",
    "history__item_id__embedding_idx",
]
HOLD = 125000


def save(path, j):
    tmp = path.with_suffix(".partial.json")
    tmp.write_text(json.dumps(j, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def inverse():
    rev = np.load("/tmp/avito-identity-resolution/train-row-id.npy", mmap_mode="r")
    file = WORK / "raw-to-train.npy"
    if not file.exists():
        v = np.lib.format.open_memmap(
            file.with_suffix(".partial.npy"), mode="w+", shape=(int(rev.max()) + 1,), dtype="i4"
        )
        v.fill(-1)
        for a in range(0, len(rev), 2**20):
            v[rev[a : a + 2**20]] = a + np.arange(len(rev[a : a + 2**20]), dtype="i4")
        v.flush()
        file.with_suffix(".partial.npy").replace(file)
    return np.load(file, mmap_mode="r")


def official(folder):
    return pl.read_parquet(
        str(folder / "*.parquet"),
        columns=["feed_id", "user_id", "timestamp", "item_id", "item_id__embedding_idx", "category_id", *C],
    ).sort("feed_id")


def gather(indices, offset, values):
    count = np.asarray(offset[indices + 1] - offset[indices], "i8")
    ends = count.cumsum()
    loc = np.repeat(offset[indices] - np.r_[0, ends[:-1]], count) + np.arange(ends[-1])
    return values[loc]


def setup():
    WORK.mkdir(exist_ok=True)
    train = inverse()
    all_users = []
    desired = []
    receipt = {}
    earliest = 2**32
    for split, root in [("val", VAL), ("test", TEST)]:
        o = WORK / split
        o.mkdir(exist_ok=True)
        data = official(root)
        earliest = min(earliest, int(data["timestamp"].min()))
        all_users.append(data["user_id"].to_numpy())
        raw = data.select(*C).explode(C).drop_nulls()
        i, idx, cat = (raw[k].to_numpy() for k in [C[0], C[4], C[1]])
        assert (i > 0).all()
        missing, c = np.unique(i[idx < 0], return_counts=True)
        chosen = (missing < len(train)) & (train[missing.clip(max=len(train) - 1)] >= 0)
        remain = missing[~chosen]
        desired.append(remain)
        np.save(o / "genuine.npy", remain)
        np.save(o / "genuine_occurrences.npy", c[~chosen])
        terms, first = np.unique(i, return_index=True)
        np.save(o / "hist-items.npy", terms)
        np.save(o / "hist-cat.npy", cat[first])
        np.save(o / "hist-idx.npy", idx[first])
        assert np.array_equal(idx[first][np.searchsorted(terms, i)], idx)
        receipt[split] = dict(
            rows=len(i),
            missing_occurrences=len(i[idx < 0]),
            missing_unique=len(missing),
            exact_train_vector=int(chosen.sum()),
            exact_occurrences=int(c[chosen].sum()),
            remaining_ids=len(remain),
            remaining_occurrences=int(c[~chosen].sum()),
        )
        if split == "val":
            pool = terms[idx[first] >= 0]
            known = np.sort(np.random.default_rng(401388).choice(pool, min(HOLD, len(pool)), replace=False))
            np.save(o / "masked.npy", known)
            desired.append(known)
    targets = np.unique(np.concatenate(desired))
    np.save(WORK / "targets.npy", targets)
    exclude = np.unique(np.concatenate(all_users))
    exclude = exclude[exclude > 0]
    np.save(WORK / "exclude.npy", exclude)
    donors = []
    inspect = {}
    for name, roster in [("old", SHARED / "donors.parquet"), ("recent", RECENT / "donors.parquet")]:
        doc = pl.read_parquet(roster, columns=["doc", "user_id", "feed_id", "timestamp"]).sort("doc")
        np.testing.assert_array_equal(doc["doc"], np.arange(len(doc)))
        uid = doc["user_id"].to_numpy()
        t = doc["timestamp"].to_numpy()
        ok = (uid > 0) & ~np.isin(uid, exclude) & (t < earliest)
        g = np.zeros(len(doc), bool)
        for split in ("val", "test"):
            folder = OUT[split] if name == "old" else RECENT / split
            terms = np.load(OUT[split] / "terms.npy", mmap_mode="r")
            source = np.load(folder / "docs.npy", mmap_mode="r")
            off = np.load(folder / "indptr.npy", mmap_mode="r")
            ix = np.searchsorted(terms, targets)
            good = (ix < len(terms)) & (terms[ix.clip(max=len(terms) - 1)] == targets)
            idx = ix[good]
            hits = gather(idx, off, source)
            g[hits] = True
        rows = doc.filter(pl.Series(g & ok)).drop("doc")
        donors.append(rows)
        inspect[name] = dict(
            rows=len(doc),
            selected=len(rows),
            latest_source=int(t.max()),
            earliest_official=earliest,
            excluded_uid=int(np.isin(uid, exclude).sum()),
        )
    selected = pl.concat(donors).unique("feed_id").sort("feed_id")
    selected.write_parquet(WORK / "selected.parquet")
    save(
        HERE / "inventory.json",
        dict(
            official=receipt,
            synthetic_known=HOLD,
            union_ids=len(targets),
            selected_snapshots=len(selected),
            different_source_buyers=selected["user_id"].n_unique(),
            banks=inspect,
        ),
    )
    print("SELECT", len(targets), len(selected), receipt, flush=True)


def extract():
    subprocess.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            str(HERE / "neighbors.cpp"),
            "-o",
            str(WORK / "neighbors.so"),
        ],
        check=True,
    )
    func = ctypes.CDLL(str(WORK / "neighbors.so")).collect
    func.argtypes = [ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 10 + [ctypes.c_char_p]
    func.restype = ctypes.c_int64
    W = WORK / "parts"
    W.mkdir(exist_ok=True)
    terms = np.load(WORK / "targets.npy")
    lu = np.full(int(terms.max()) + 1, -1, "i4")
    lu[terms] = np.arange(len(terms), dtype="i4")
    roster = pl.read_parquet(WORK / "selected.parquet")
    ff = roster["feed_id"].to_numpy()
    files = json.loads(INVENTORY.read_text())
    events = 0
    processed = 0
    for name, path in sorted(files.items()):
        j = int(name.split("-")[1])
        dst = W / f"{j:03d}.npy"
        tmp = dst.with_suffix(".partial.npy")
        raw = (
            pl.scan_parquet(path)
            .select("feed_id", "user_id", "timestamp", *C)
            .filter(pl.col("feed_id").is_in(pl.Series(ff).implode()))
            .collect()
        )
        n = raw[C[0]].list.len().to_numpy()
        off = np.r_[0, n.cumsum(dtype="i4")].astype("i4")
        v = [
            np.ascontiguousarray(raw[k].explode().drop_nulls().to_numpy(), dtype=kind)
            for k, kind in zip(C, ["i4", "i1", "i1", "i1", "i4"])
        ]
        arr = [
            lu,
            off,
            *[
                np.ascontiguousarray(raw[k].to_numpy(), dtype="i4")
                for k in ["feed_id", "user_id", "timestamp"]
            ],
            *v,
        ]
        count = func(len(raw), len(lu), *[a.ctypes.data for a in arr], bytes(tmp))
        assert count >= 0
        tmp.replace(dst)
        events += count
        processed += len(raw)
        if (j + 1) % 96 == 0:
            print("CONTEXT", j + 1, events, flush=True)
    assert processed == len(roster)
    save(WORK / "raw.json", dict(records=events, selected_source_snapshots=processed))
    print("STAGED", events, flush=True)


if __name__ == "__main__":
    setup()
    extract()

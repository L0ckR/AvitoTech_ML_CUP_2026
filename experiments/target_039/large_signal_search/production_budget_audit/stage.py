"""Reconstruct the submitted eight-shard priors and freeze equal-budget expansions."""

import argparse
import io
import json
import zlib
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-production-budget-audit")
MAN = ROOT / "experiments/neural_fulltrain_20261117/preparation/preparation.json"
INVENTORY = Path("/tmp/avito-prospective-choices/inventory.json")
PREP = ROOT / "experiments/neural_fulltrain_20261117/preparation/prior-map.json"
VAL = Path("/tmp/avito-model-plan/real_val/impressions")
TEST = Path("/tmp/avito-ml-cup-2026/neural-raw/test/impressions")
ARCHIVE8 = Path("/tmp/avito-fulltrain-prior-check/item_priors.parquet")
FEATURE = ("item_log_views", "item_engagement", "item_log_history_users")
DEFAULT = (0.0, 1.0, 0.0)
SEED = 870064


def write(path, obj):
    tmp = path.with_suffix(".partial.json")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def npy(path, val):
    tmp = path.with_suffix(".partial.npy")
    np.save(tmp, val)
    tmp.replace(path)


def inventory():
    sources = json.loads(INVENTORY.read_text())
    manifest = json.loads(MAN.read_text())
    names = sorted(sources)
    part = [Path(sources[x]) for x in names]
    assert [p.name for p in part] == names
    expected = {
        Path(v["path"]).name: v for v in manifest["files"] if v["path"].startswith("train/impressions/")
    }
    assert len(expected) == len(part) == 512 and set(names) == set(expected)
    eight = [int(k.split("-")[1]) for k in json.loads(PREP.read_text())["source_parts"]]
    assert len(eight) == 8
    rng = np.random.default_rng(SEED)
    rest = sorted(set(range(512)) - set(eight))
    extra = rng.choice(rest, 56, replace=False).tolist()
    sixtyfour = sorted(eight + extra)
    return part, expected, eight, sixtyfour, {v["part"]: v for v in manifest["splits"]["train"]["parts"]}


def initialize():
    WORK.mkdir(exist_ok=True)
    (WORK / "strict-parts").mkdir(exist_ok=True)
    frames = []
    terms = []
    min_time = 2**63
    table = pl.read_parquet(ARCHIVE8)
    small = pl.read_parquet(ROOT / "solution/item_priors.parquet")
    assert table.sort("item_id").equals(small.sort("item_id"), null_equal=True)
    for mode, folder in [("val", VAL), ("test", TEST)]:
        out = WORK / mode
        out.mkdir(exist_ok=True)
        raw = pl.read_parquet(
            str(folder / "*.parquet"), columns=["feed_id", "user_id", "timestamp", "item_id"]
        )
        min_time = min(min_time, int(raw["timestamp"].min()))
        frames.append(raw["user_id"].to_numpy())
        keys = raw.select("feed_id", "item_id").explode("item_id").sort("feed_id", "item_id")
        assert not keys.is_duplicated().any()
        keys.write_parquet(out / "keys.parquet")
        ids = np.unique(keys["item_id"].to_numpy())
        terms.append(ids)
        npy(out / "terms.npy", ids)
        pri = (
            pl.DataFrame({"item_id": ids})
            .join(table, on="item_id", how="left", maintain_order="left", validate="1:1")
            .select(*[pl.col(k).fill_null(d) for k, d in zip(FEATURE, DEFAULT)])
            .to_numpy()
        )
        npy(out / "old8.npy", pri.astype("f4"))
    universe = np.unique(np.concatenate(terms))
    npy(WORK / "terms.npy", universe)
    users = np.unique(np.concatenate(frames))
    npy(WORK / "excluded.npy", users[users > 0])
    files, _, eight, sixty, _ = inventory()
    write(
        WORK / "source.json",
        dict(raw=len(files), eval_min_time=min_time, raw_8=eight, nested_64=sixty, term_count=len(universe)),
    )
    print("BASE READY", len(universe), flush=True)


def flat(r, name):
    return r[name].explode().drop_nulls().to_numpy()


def scan():
    directory = WORK / "strict-parts"
    directory.mkdir(exist_ok=True)
    parts, validation, eight, sixty, manifest = inventory()
    allids = np.load(WORK / "terms.npy")
    lookup = np.full(int(allids.max()) + 1, -1, "i4")
    lookup[allids] = np.arange(len(allids), dtype="i4")
    users = np.load(WORK / "excluded.npy")
    excluded = np.zeros(max(2485000, int(users.max() + 2)), bool)
    excluded[users] = True
    criteria = json.loads((WORK / "source.json").read_text())

    def index(ids):
        match = (ids > 0) & (ids < len(lookup))
        out = np.full(len(ids), -1, "i4")
        out[match] = lookup[ids[match]]
        return out

    order = eight + [j for j in sixty if j not in eight] + [j for j in range(512) if j not in sixty]
    for ix, partnum in enumerate(order):
        path = parts[partnum]
        destination = directory / f"{partnum:03d}.npz"
        metadata = directory / f"{partnum:03d}.json"
        if destination.exists() and metadata.exists():
            continue
        raw_bytes = path.read_bytes()
        meta = validation[path.name]
        assert len(raw_bytes) == meta["bytes"] and zlib.crc32(raw_bytes) == meta["crc32"]
        r = pl.read_parquet(
            io.BytesIO(raw_bytes),
            columns=[
                "feed_id",
                "user_id",
                "timestamp",
                "item_id",
                "pos",
                "target",
                "category_id",
                "item_id__embedding_idx",
                "user_embedding",
                "history__item_id",
                "history__item_id__embedding_idx",
            ],
        ).sort("timestamp", "feed_id")
        del raw_bytes
        f, u, t = [r[k].to_numpy() for k in ["feed_id", "user_id", "timestamp"]]
        assert t.max() < criteria["eval_min_time"] and len(np.unique(f)) == len(f)
        size = r["item_id"].list.len().to_numpy()
        hlen = r["history__item_id"].list.len().to_numpy()
        a = np.r_[0, size.cumsum(dtype="i8")[:-1]]
        assert np.all(size > 0)
        y = flat(r, "target")
        pos = flat(r, "pos").astype("i4")
        cat = flat(r, "category_id").astype("i4")
        iid = flat(r, "item_id")
        hids = flat(r, "history__item_id")
        ci = flat(r, "item_id__embedding_idx")
        hi = flat(r, "history__item_id__embedding_idx")
        assert len(y) == size.sum() and len(hids) == hlen.sum()
        k = np.add.reduceat(y, a, dtype="i8")
        hs = r["history__item_id"].list.n_unique().to_numpy()
        uniq = r["item_id"].list.n_unique().to_numpy()
        uanon = u == 0
        raw_stat = manifest[path.name]
        assert (len(f), len(iid), int(t.min()), int(t.max())) == (
            raw_stat["feeds"],
            raw_stat["candidates"],
            raw_stat["timestamp_min"],
            raw_stat["timestamp_max"],
        )
        np.savez(
            directory / f"{partnum:03d}-roster.npz",
            feed=f,
            size=size,
            positives=k.astype("i2"),
            hlen=hlen,
            user=u,
            time=t,
        )
        missing = ci < 0
        hmissing = hi < 0
        vzero = ~np.any(flat(r, "user_embedding").reshape(len(f), 128), axis=1)
        seen = u < len(excluded)
        reject = np.zeros(len(u), bool)
        reject[seen] = excluded[u[seen]]
        allowed = (u > 0) & ~reject
        shown = np.repeat(allowed, size)
        older = np.arange(len(hi)) - np.repeat(np.r_[0, hlen.cumsum(dtype="i8")[:-1]], hlen) >= 128
        stats = dict(
            crc32=int(meta["crc32"]),
            feeds=len(f),
            candidates=len(y),
            positives=int(k.sum()),
            negative_sampling=0,
            candidate_repeat_occurrences=int((size - uniq).sum()),
            feeds_with_repeated_candidate=int((size > uniq).sum()),
            history_events=len(hi),
            history_repeat_within_feed_occurrences=int((hlen - hs).sum()),
            history_beyond128=int(older.sum()),
            history_beyond256=int(np.maximum(hlen.astype("i8") - 256, 0).sum()),
            feeds_history_above128=int((hlen > 128).sum()),
            feeds_at256=int((hlen == 256).sum()),
            feeds_history_empty=int((hlen == 0).sum()),
            feeds_anon=int(uanon.sum()),
            feeds_without_user_vec=int(vzero.sum()),
            max_size=int(size.max()),
            max_history=int(hlen.max()),
            candidate_vector_missing=int(missing.sum()),
            positive_vector_missing=int(y[missing].sum()),
            history_vector_missing=int(hmissing.sum()),
            history_vector_missing_beyond128=int(np.sum(older & hmissing)),
            source_eligible_feeds=int(allowed.sum()),
            source_eligible_candidates=int(shown.sum()),
            source_eligible_positives=int(y[shown].sum()),
            source_eligible_history=int(hlen[allowed].sum()),
        )
        ii = index(iid)
        h = index(hids)
        end = np.repeat(np.maximum.reduceat(pos, a), size)
        bucket = (np.repeat(size, size) > 50).astype("i4") + (np.repeat(size, size) >= 120)
        edge = (pos == end).astype("i4") + 2 * (pos == end - 2)
        group = ((cat * 32768 + pos) * 4 + edge) * 3 + bucket
        where = np.flatnonzero(shown)
        keep = where[ii[where] >= 0]
        rng = np.random.default_rng(612110 + partnum)
        sham = where[rng.permutation(len(where))]
        sham = sham[np.argsort(group[sham], kind="stable")]
        ss = np.r_[0, np.flatnonzero(np.diff(group[sham])) + 1]
        ns = np.diff(np.r_[ss, len(sham)])
        previous = np.arange(len(sham)) - 1
        previous[ss] = ss + ns - 1
        fake = np.zeros(len(y), "i1")
        fake[sham] = y[sham[previous]]
        assert int(y[where].sum()) == int(fake[where].sum())
        assert np.array_equal(np.add.reduceat(y[sham], ss), np.add.reduceat(fake[sham], ss))
        uu = np.repeat(u, hlen)
        hk = (h >= 0) & np.repeat(allowed, hlen)
        packed = (h[hk].astype("u8") << 32) | uu[hk].astype("u8")
        history = np.unique(packed)
        inp = dict(
            i=ii[keep],
            pos=pos[keep].astype("i2"),
            y=y[keep],
            s=fake[keep],
            hist=history,
            poscount=np.bincount(pos[where]),
            possum=np.bincount(pos[where], weights=y[where]).astype("i8"),
        )
        if partnum in eight:
            keep8 = ii >= 0
            m = h >= 0
            inp.update(
                rawi=ii[keep8],
                rawpos=pos[keep8].astype("i2"),
                rawy=y[keep8],
                rawhist=np.unique((h[m].astype("u8") << 32) | uu[m].astype("u8")),
                rawposcount=np.bincount(pos),
                rawpossum=np.bincount(pos, weights=y).astype("i8"),
            )
        tmp = destination.with_suffix(".partial.npz")
        np.savez(tmp, **inp)
        tmp.replace(destination)
        write(metadata, stats)
        if (ix + 1) % 32 == 0 or ix == 7:
            print("ASCAN", ix + 1, flush=True)
    print("ALL SCANNED", flush=True)


def aggregate(indices, name, raw=False):
    universe = np.load(WORK / "terms.npy")
    size = len(universe)
    n = len(indices)
    p = np.zeros(32768, "i8")
    pos_y = p.copy()
    hist = []
    prefix = "raw" if raw else ""
    shards = []
    for j in indices:
        file = WORK / "strict-parts" / f"{j:03d}.npz"
        if not file.exists():
            raise FileNotFoundError(f"Missing stage for source shard {j}: {file}")
        shards.append(file)
        with np.load(file) as z:
            for dest, k in [(p, "poscount"), (pos_y, "possum")]:
                v = z[prefix + k]
                dest[: len(v)] += v
            hist.append(z[prefix + "hist"])
    rate = (pos_y + 0.4) / (p + 20)
    joint, counts = np.unique(np.concatenate(hist), return_counts=True)
    del hist
    # A buyer appearing in m different shards enters a random 8-shard draw with this exact probability.
    m = np.arange(n + 1)
    miss = np.ones(n + 1, "f8")
    for j in range(8):
        miss *= np.maximum(n - m - j, 0) / (n - j)
    history = np.bincount((joint >> 32).astype("i4"), weights=(1 - miss)[counts], minlength=size)
    del joint, counts
    shown = np.zeros(size, "i8")
    target = shown.copy()
    sham = shown.copy()
    expect = np.zeros(size, "f8")
    for file in shards:
        with np.load(file) as z:
            ii = z[prefix + "i"]
            yy = z[prefix + "y"]
            pp = z[prefix + "pos"]
            ss = z["s"] if not raw else yy
            ids, inv = np.unique(ii, return_inverse=True)
            shown[ids] += np.bincount(inv)
            target[ids] += np.bincount(inv, weights=yy).astype("i8")
            sham[ids] += np.bincount(inv, weights=ss).astype("i8")
            expect[ids] += np.bincount(inv, weights=rate[pp])
    scale = 8 / n
    views = np.log1p(shown.astype("f4") * np.float32(scale))
    hlog = np.log1p(history.astype("f4"))
    ef = 1 + scale * expect
    exposure = {
        "views": shown,
        "targets": target,
        "shuffled": sham,
        "expected": expect,
        "history8_equivalent": history,
    }
    np.savez(WORK / (name + "-counts.npz"), **exposure)
    for mode in ["val", "test"]:
        out = WORK / mode
        ids = np.load(out / "terms.npy")
        sel = np.searchsorted(universe, ids)
        np.testing.assert_array_equal(universe[sel], ids)
        for tag, sy in [(name, target)] + ([("sham512", sham)] if name == "real512" else []):
            arr = np.column_stack([views[sel], ((1 + scale * sy[sel]) / ef[sel]).astype("f4"), hlog[sel]])
            npy(out / (tag + ".npy"), arr)
            if raw:
                baseline = np.load(out / "old8.npy")
                np.testing.assert_allclose(arr, baseline, atol=1e-6, rtol=1e-6)
    print("PUBLISHED", name, flush=True)


def main(mode):
    if mode == "init":
        initialize()
        return
    if mode == "scan":
        scan()
        return
    _, _, eight, sixty, _ = inventory()
    if mode == "publish":
        for k, name, raw in [(eight, "replay8", True), (eight, "real8", False), (sixty, "real64", False)]:
            aggregate(k, name, raw)
        panels = [
            eight,
            *np.array_split(np.random.default_rng(SEED + 1).permutation(sorted(set(sixty) - set(eight))), 7),
        ]
        for j, source in enumerate(panels):
            if j:
                aggregate(source, f"panel8_{j}", False)
            else:
                for split in ["val", "test"]:
                    path = WORK / split
                    npy(path / "panel8_0.npy", np.load(path / "real8.npy"))
        write(HERE / "panels.json", {"panels": [[int(i) for i in k] for k in panels]})
        aggregate(range(512), "real512", False)
        for split in ["val", "test"]:
            write(
                WORK / split / "ready.json",
                dict(
                    split=split,
                    columns=FEATURE,
                    arms=[
                        "old8",
                        "real8",
                        "real64",
                        "real512",
                        "sham512",
                        *[f"panel8_{j}" for j in range(8)],
                    ],
                ),
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["init", "scan", "publish"])
    main(cli.parse_args().mode)

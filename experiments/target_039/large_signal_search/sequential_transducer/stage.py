"""Write every raw occurrence exactly once; make complete shard directories visible atomically."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import os
import tempfile
import time
import shutil

import numpy as np
import polars as pl

from .data import RAW, ROOT, Shard, parts, vectors
from ..all_shards_boost.stage import pos_bins

HERE = Path(__file__).resolve().parent
X = [f"f{j}" for j in range(1, 6)]
HC = dict(
    hidx="history__item_id__embedding_idx",
    hid="history__item_id",
    hcat="history__category_id",
    htype="history__event_type",
    hsource="history__event_source",
)
CC = dict(iid="item_id", idx="item_id__embedding_idx", cat="category_id")
COUNT = {
    "train": (512, 3151208, 246745836),
    "val": (64, 14423, 1389971),
    "test": (64, 28595, 2904806),
}


def inventory(split):
    names = (
        json.loads(
            Path("/tmp/avito-prospective-choices/inventory.json").read_text()
        ).values()
        if split == "train"
        else (RAW[split] / "impressions").glob("*.parquet")
    )
    out = {int(Path(path).name.split("-")[1]): Path(path) for path in names}
    assert set(out) == set(range(COUNT[split][0])) and all(
        p.is_file() for p in out.values()
    )
    return out


def compare_row(d, raw, row):
    b = d.batch([row])
    sz = int(b["size"][0])
    h = int(b["hlen"][0])
    assert (b["feed"][0], b["uid"][0], b["timestamp"][0]) == (
        raw["feed_id"][row],
        raw["user_id"][row],
        raw["timestamp"][row],
    )
    np.testing.assert_array_equal(b["user"][0], raw["user_embedding"][row].to_numpy())
    for k, c in HC.items():
        np.testing.assert_array_equal(b[k][0], raw[c][row].to_numpy()[:128])
    for k, c in CC.items():
        np.testing.assert_array_equal(b[k][0], raw[c][row].to_numpy())
    for c in ["target", "pos"]:
        check = raw[c][row].to_numpy() if c in raw.columns else np.full(sz, -1)
        np.testing.assert_array_equal(b[c][0], check)
    if "pos" in raw.columns:
        p = raw["pos"][row].to_numpy()
        np.testing.assert_array_equal(b["pos_cell"][0], pos_bins(p, p.max()))
    for j, c in enumerate(X):
        x = raw[c][row].to_numpy()
        np.testing.assert_array_equal(b["x"][0, :, j], x)
        # Independent reference for ties: 1 + number strictly lower + half the number of other equals.
        rank = (
            (x[None, :] < x[:, None]).sum(axis=1)
            + ((x[None, :] == x[:, None]).sum(axis=1) + 1) / 2
        ) / sz
        # Missing raw numeric values have a zero rank in the advertised denominator n.
        rank = np.where(np.isfinite(x), rank, 0)
        np.testing.assert_allclose(rank, b["rank"][0, :, j], rtol=0, atol=3e-8)
    assert not b["hpad"].any() and b["hpad"].shape == (1, h)


def one(split, number, path):
    root = ROOT / split
    root.mkdir(parents=True, exist_ok=True)
    dest = root / f"{number:03d}"
    if dest.exists():
        card = json.loads((dest / "card.json").read_text())
        assert card["part"] == number and card["source"] == path.name
        return card
    tmp = Path(tempfile.mkdtemp(prefix=f".{number:03d}-", dir=root))
    try:
        raw = pl.read_parquet(path)
        assert raw["feed_id"].n_unique() == len(raw) and not raw["feed_id"].null_count()

        def save(name, a):
            np.save(tmp / (name + ".npy"), a, allow_pickle=False)

        for k, c in [
            ("uid", "user_id"),
            ("feed", "feed_id"),
            ("timestamp", "timestamp"),
        ]:
            save(k, raw[c].to_numpy().astype("i4", copy=False))
        size = raw["item_id"].list.len().to_numpy().astype("i4")
        assert size.min() > 0
        count = int(size.sum())
        offset = np.r_[0, size.cumsum(dtype="i4")]
        save("size", size)
        save("offset", offset)
        all_c = (
            list(CC.values()) + X + [c for c in ["pos", "target"] if c in raw.columns]
        )
        for c in all_c:
            np.testing.assert_array_equal(raw[c].list.len().to_numpy(), size)

        def flat(c):
            return raw[c].explode().to_numpy()

        for k, c in CC.items():
            a = flat(c)
            assert a.dtype.kind == "i"
            save(k, a)
        if split == "train":
            p = flat("pos")
            assert p.dtype == np.int16 and p.min() >= 0
            end = np.maximum.reduceat(p, offset[:-1])
            ps = pos_bins(p, np.repeat(end, size))
        else:
            assert "pos" not in raw.columns
            p = np.full(count, -1, "i2")
            ps = np.zeros(count, "u2")
        save("pos", p)
        save("pos_cell", ps)
        if split != "test":
            y = flat("target")
            assert y.dtype == np.int8 and y.min() >= 0 and y.max() <= 1
            y_count = int(y.sum())
        else:
            assert "target" not in raw.columns
            y = np.full(count, -1, "i1")
            y_count = 0
        save("target", y)
        x = np.column_stack([flat(c) for c in X])
        assert x.dtype == np.float32
        assert not np.isinf(x).any()
        save("x", x)
        ranks = raw.select(
            [
                (
                    pl.col(c)
                    .list.eval(
                        2
                        * pl.element()
                        .fill_nan(None)
                        .rank(method="average")
                        .fill_null(0)
                    )
                    .explode()
                    .cast(pl.UInt16)
                ).alias(c)
                for c in X
            ]
        ).to_numpy(order="c")
        assert ranks.max() <= 2 * size.max()
        save("rank2", ranks)
        u = raw["user_embedding"]
        assert np.all(u.list.len().to_numpy() == 128)
        uv = u.explode().to_numpy().reshape(-1, 128)
        assert uv.dtype == np.int8
        save("user", uv)
        raw_len = (
            raw["history__item_id"].list.len().fill_null(0).to_numpy().astype("i4")
        )
        hn = np.minimum(raw_len, 128)
        save("hlen", hn.astype("u1"))
        valid_mask = np.arange(128)[None, :] < hn[:, None]
        for k, c in HC.items():
            np.testing.assert_array_equal(
                raw[c].list.len().fill_null(0).to_numpy(), raw_len
            )
            s = raw[c].filter(pl.Series(hn > 0)).list.slice(0, 128).explode()
            assert s.null_count() == 0
            a = s.to_numpy()
            assert a.dtype.kind == "i"
            padded = np.full((len(raw), 128), -1 if k == "hidx" else 0, a.dtype)
            padded[valid_mask] = a
            if k == "hidx":
                assert a.min(initial=-1) >= -1 and a.max(initial=-1) < len(
                    vectors(split)
                )
            save(k, padded)
        e = flat("item_id__embedding_idx")
        assert e.min() >= -1 and e.max() < len(vectors(split))
        card = dict(
            split=split,
            part=number,
            source=path.name,
            feeds=len(raw),
            rows=count,
            positives=y_count,
            total_raw_history=int(raw_len.sum()),
            total_used_history=int(hn.sum()),
            empty_history=int((hn == 0).sum()),
            candidate_idx_missing=int((e < 0).sum()),
            max_candidates=int(size.max()),
            nonfinite_values=int((~np.isfinite(x)).sum()),
            min_time=int(raw["timestamp"].min()),
            max_time=int(raw["timestamp"].max()),
        )
        (tmp / "card.json").write_text(json.dumps(card) + "\n")

        # Validate through the published reader before exposing this name to any trainer.
        draft = Shard.__new__(Shard)
        draft._open(tmp)
        for row in {0, len(raw) - 1, int(np.argmin(hn)), int(np.argmax(size))}:
            compare_row(draft, raw, row)
        tmp.rename(dest)
        return card
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def audit(split):
    numbers = parts(split)
    assert numbers == list(range(COUNT[split][0]))
    cards = []
    ids = []
    offsets = []
    for number in numbers:
        sd = Shard(split, number)
        meta = json.loads((sd.path / "card.json").read_text())
        cards.append(meta)
        ids.append(np.array(sd.feed))
        assert sd.offset[0] == 0 and np.array_equal(np.diff(sd.offset), sd.size)
        if split in ["val", "test"]:
            offsets.append(
                pl.DataFrame(
                    {
                        "feed_id": np.repeat(sd.feed, sd.size),
                        "item_id": sd.iid,
                        **({"target": sd.target} if split == "val" else {}),
                    }
                )
            )
    totals = {
        k: int(sum(c[k] for c in cards))
        for k in [
            "feeds",
            "rows",
            "positives",
            "total_raw_history",
            "total_used_history",
            "empty_history",
            "candidate_idx_missing",
            "nonfinite_values",
        ]
    }
    if split == "test":
        totals["positives"] = None
    u = np.concatenate(ids)
    assert len(np.unique(u)) == len(u)
    assert (len(cards), totals["feeds"], totals["rows"]) == COUNT[split]
    if split in ["val", "test"]:
        keys = ["feed_id", "item_id"]
        reference = (
            pl.scan_parquet(str(RAW[split] / "impressions/*.parquet"))
            .select(*keys, "target")
            .explode("item_id", "target")
            .sort(keys)
            .collect()
            if split == "val"
            else pl.read_parquet(
                RAW[split] / "sample_submission.parquet", columns=keys
            ).sort(keys)
        )
        built = pl.concat(offsets).sort(keys)
        assert built.cast(reference.schema).equals(reference) and built.select(
            pl.struct(keys).n_unique()
        ).item() == len(built)
    return dict(
        shards=len(cards),
        **totals,
        earliest=min(c["min_time"] for c in cards),
        latest=max(c["max_time"] for c in cards),
        full_official_eval_keys_verified=split in ["val", "test"],
        full_official_val_labels_verified=split == "val",
        verified_raw_samples_every_shard=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    start = time.monotonic()
    report = {}
    allpaths = {s: inventory(s) for s in RAW}
    for split, nums in [
        ("val", range(64)),
        ("train", range(16)),
        ("test", range(64)),
        ("train", range(16, 512)),
    ]:
        with ThreadPoolExecutor(args.workers) as worker:
            for j, card in enumerate(
                worker.map(lambda n: one(split, n, allpaths[split][n]), nums)
            ):
                if (j + 1) % 16 == 0:
                    print(
                        split,
                        card["part"],
                        "ready",
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
        if len(parts(split)) == COUNT[split][0]:
            report[split] = audit(split)
            tmp = HERE / "input-audit.partial"
            tmp.write_text(json.dumps(report, indent=2) + "\n")
            os.replace(tmp, HERE / "input-audit.json")
            print(split, report[split], flush=True)


if __name__ == "__main__":
    main()

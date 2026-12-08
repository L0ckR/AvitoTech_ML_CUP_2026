"""Replay source records from raw histories and measure coverage on official full slates."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from .fit import unit
from .stage import C, HERE, INVENTORY, TEST, VAL, WORK, official, save
from ...choice_expert.evaluate import FIT_END, TUNE_END
from ...market.graph import RAW_TRAIN, embeddings


def original_neighbors(ids, categories, types, sources, indices, p):
    block = lambda rank: int(rank >= 16) + int(rank >= 64)
    available = [
        q
        for q in range(max(0, p - 16), min(len(ids), p + 17))
        if ids[q] != ids[p]
        and indices[q] >= 0
        and block(p) == block(q)
        and (categories[q], types[q], sources[q]) == (categories[p], types[p], sources[p])
    ]
    found = set()
    result = []
    for q in sorted(available, key=lambda q: (abs(p - q), q)):
        if ids[q] not in found:
            result.append((q, indices[q], abs(q - p)))
            found.add(ids[q])
        if len(result) == 4:
            break
    return result


def main():
    source = np.load(WORK / "records.npy", mmap_mode="r")
    terms = np.load(WORK / "targets.npy")
    counts = np.load(WORK / "n-all.npy")
    offsets = np.r_[0, counts.cumsum(dtype="i8")]
    official_users = np.load(WORK / "exclude.npy")
    roster = pl.read_parquet(WORK / "selected.parquet")
    assert not np.intersect1d(official_users, roster["user_id"].to_numpy()).size
    assert roster["user_id"].min() > 0
    assert np.all(
        (source[1:, 0] > source[:-1, 0])
        | ((source[1:, 0] == source[:-1, 0]) & (source[1:, 1] > source[:-1, 1]))
    )
    rng = np.random.default_rng(401443)
    raw_ids = np.load(WORK / "val/items.npy")
    numbers = np.load(WORK / "val/n_donors.npy")
    choose = np.concatenate(
        [rng.choice(np.flatnonzero(numbers == n), 12, replace=False) for n in [2, 3, 5, 8]]
    )
    sample = raw_ids[choose]
    sample_rows = np.searchsorted(terms, sample)
    seq = np.concatenate([source[offsets[row] : offsets[row + 1]] for row in sample_rows])
    needed = set(seq[:, 3].tolist())
    raw = {}
    files = json.loads(INVENTORY.read_text())
    for name, path in sorted(files.items()):
        num = int(name.split("-")[1])
        other = Path("/tmp/avito-production-budget-audit/strict-parts") / f"{num:03d}-roster.npz"
        with np.load(other) as roster_part:
            select = sorted(needed.intersection(roster_part["feed"].tolist()))
        if select:
            data = (
                pl.scan_parquet(path)
                .select("feed_id", "user_id", "timestamp", *C)
                .filter(pl.col("feed_id").is_in(select))
                .collect()
            )
            for row in data.iter_rows():
                raw[row[0]] = row
    assert len(raw) == len(needed)
    reverse = np.load("/tmp/avito-identity-resolution/train-row-id.npy", mmap_mode="r")
    bank = embeddings(RAW_TRAIN)
    total = {}
    traces = []
    for record in seq:
        term, uid, timestamp, feed, cat, code, p, count = map(int, record[:8])
        _, buyer, t, ids, categories, types, sources, indices = raw[feed]
        assert (buyer, t, ids[p], categories[p], types[p] * 256 + sources[p]) == (
            uid,
            timestamp,
            terms[term],
            cat,
            code,
        )
        neighbors = original_neighbors(ids, categories, types, sources, indices, p)
        assert len(neighbors) == count
        assert [v[1] for v in neighbors] == record[8 : 8 + count].tolist()
        assert [v[2] for v in neighbors] == record[12 : 12 + count].tolist()
        earlier = [q for q in range(p) if ids[q] == ids[p]]
        assert all(not original_neighbors(ids, categories, types, sources, indices, q) for q in earlier)
        aggregate = np.zeros(128, "f8")
        for q, vecidx, gap in neighbors:
            assert reverse[vecidx] == ids[q] and ids[p] != ids[q]
            vec = bank[vecidx].astype("f8")
            aggregate += vec / (np.linalg.norm(vec) * (1 + gap))
        total.setdefault(term, np.zeros(128, "f8"))
        total[term] += aggregate / np.linalg.norm(aggregate)
        if len(traces) < 4:
            traces.append(
                dict(
                    feed=feed,
                    utc=t,
                    item=ids[p],
                    source_buyer=buyer,
                    position=p,
                    neighbors=[ids[q] for q, _, _ in neighbors],
                    gaps=[g for _, _, g in neighbors],
                )
            )
    reproduced = unit(np.stack([total[k] for k in sample_rows])) @ np.load(WORK / "val/rotation.npy")
    delivered = unit(np.load(WORK / "val/real.npy", mmap_mode="r")[choose])
    err = float(np.max(np.abs(reproduced - delivered)))
    assert err < 5e-6
    sums = {}
    unique_by_split = []
    min_time = 2**32
    for split, folder in [("val", VAL), ("test", TEST)]:
        data = official(folder)
        t = data["timestamp"].to_numpy()
        min_time = min(min_time, int(t.min()))
        path = WORK / split
        supported = np.load(path / "items.npy")
        unique_by_split.append(supported)
        real, sham, center = [
            np.load(path / (key + ".npy"), mmap_mode="r") for key in ["real", "sham", "center"]
        ]
        norms = [np.linalg.norm(a, axis=1) for a in [real, sham, center]]
        matched = np.searchsorted(supported, np.load(path / "sham_item.npy"))
        assert np.array_equal(real[matched], sham)
        n = np.load(path / "n_donors.npy")
        cat = np.load(path / "cat.npy")
        assert np.array_equal(cat, cat[matched]) and (n >= 2).all() and (np.diff(supported) > 0).all()
        coverage = []
        for ids, idx in data.select(C[0], C[4]).iter_rows():
            idx = np.asarray(idx)
            item_id = np.asarray(ids, dtype="i4")
            rows = np.searchsorted(supported, item_id)
            hit = (rows < len(supported)) & (supported[np.minimum(rows, len(supported) - 1)] == item_id)
            assert not hit[idx >= 0].any()
            coverage.append([len(ids), sum(idx < 0), sum(hit), sum(hit[:16]), sum(hit[:64]), sum(hit[:128])])
        v = np.asarray(coverage)
        masks = {"all": np.ones(len(t), bool)}
        if split == "val":
            masks.update(old=t <= FIT_END, early=(t > FIT_END) & (t <= TUNE_END), late=t > TUNE_END)
        coverage_rows = {}
        for key, m in masks.items():
            h = v[m]
            coverage_rows[key] = dict(
                total_feeds=len(h),
                covered_feeds=int((h[:, 2] > 0).sum()),
                covered_feeds_first16=int((h[:, 3] > 0).sum()),
                coverage_occurrences=int(h[:, 2].sum()),
                coverage_occurrences_first16=int(h[:, 3].sum()),
                coverage_occurrences_first64=int(h[:, 4].sum()),
                coverage_occurrences_first128=int(h[:, 5].sum()),
                total_history_events=int(h[:, 0].sum()),
                originally_missing_events=int(h[:, 1].sum()),
            )
        sums[split] = dict(
            coverage=coverage_rows,
            zero_norms=[int((x < 1e-7).sum()) for x in norms],
            maximum_real_sham_norm_difference=float(np.max(np.abs(norms[0] - norms[1]))),
            maximum_real_center_norm_difference=float(np.max(np.abs(norms[0] - norms[2]))),
        )
    assert roster["timestamp"].max() < min_time
    save(
        HERE / "audit.json",
        dict(
            covered_unique_union=len(np.union1d(*unique_by_split)),
            originally_exact_vector_absent_union=len(
                np.union1d(np.load(WORK / "val/genuine.npy"), np.load(WORK / "test/genuine.npy"))
            ),
            independent_source_records=len(source),
            independent_source_buyers=int(roster["user_id"].n_unique()),
            common_buyers_source_vs_official=0,
            source_latest=int(roster["timestamp"].max()),
            minimum_official=min_time,
            sampled_items=len(sample),
            sampled_records=len(seq),
            sampled_source_feeds=len(raw),
            largest_abs_difference_fp64_context_vs_published_direction=err,
            raw_examples=traces,
            official=sums,
        ),
    )
    print("REPLAY", len(seq), err, sums, flush=True)


if __name__ == "__main__":
    main()

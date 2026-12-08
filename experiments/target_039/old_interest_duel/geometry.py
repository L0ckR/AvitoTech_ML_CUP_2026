"""Label-free paired candidate similarities to the same historical listings."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from experiments.neural_fulltrain_20261117.compare import digest, ordinal
from experiments.target_039.audience_item_response.calibrate import ARCHIVE
from experiments.target_039.error_led_signal.recurrence import RECENT, VAL, WORK as RECURRENCE
from experiments.target_039.learner.context import retrieve, vectors
from experiments.target_039.learner.fit import FIT_END, KEYS, OOF, SEEDS, TUNE_END

WORK = Path("/tmp/avito-old-interest-duel")
PAIR_KEYS = ["feed_id", "challenger_id", "incumbent_id"]
FEATURES = ["duel_item_cos", "duel_old_overlap", "duel_old_anchor_gap", "duel_old_mean_gap",
            "duel_recent_victim_gap", "duel_recent_available"]


def ranks_and_flags(paths):
    """Read just IDs, demographics-free eligibility metadata and archived prediction scores."""
    meta = pl.read_parquet(paths, columns=["feed_id", "timestamp", "user_id"])
    protected = meta.filter((pl.col("timestamp") > FIT_END) & (pl.col("user_id") > 0))["user_id"].unique()
    keep = meta.filter(
        (pl.col("timestamp") > FIT_END) | ~pl.col("user_id").is_in(protected.implode()).fill_null(False)
    )
    if len(keep) != 7_533 + 6_880:
        raise ValueError("Fit/held feed roster does not match the clean protocol")
    archive = pl.read_parquet(ARCHIVE, columns=[*KEYS, "score"]).sort(KEYS)
    held = archive.select(*KEYS, pl.Series("r02", ordinal(*(archive[k].to_numpy() for k in [*KEYS, "score"]))))
    oof_ranks = []
    keys = None
    for seed in SEEDS:
        source = pl.read_parquet(OOF / f"oof_nn_seed-{seed}.parquet", columns=[*KEYS, "score"]).sort(KEYS)
        if keys is None:
            keys = source.select(KEYS)
        elif not keys.equals(source.select(KEYS)):
            raise ValueError("OOF candidate keys disagree across seeds")
        oof_ranks.append(ordinal(*(source[k].to_numpy() for k in [*KEYS, "score"])))
    ranks = ordinal(*(keys[k].to_numpy() for k in KEYS), np.mean(oof_ranks, axis=0, dtype=np.float64))
    earlier = keys.with_columns(pl.Series("r02", ranks))
    scores = pl.concat([earlier, held], how="vertical_relaxed").with_columns(pl.col(KEYS).cast(pl.Int32))
    flags = pl.read_parquet(RECURRENCE / "rows.parquet", columns=[*KEYS, "raw_old_only"])
    return (scores.join(keep.select("feed_id", "timestamp"), on="feed_id", validate="m:1")
            .join(flags, on=KEYS, validate="1:1").sort(KEYS))


def features(cids, vids, cvec, vvec, hids, hvec):
    """Return six challenger-major matrices. Input vectors are unit-normalized or zero."""
    shape = len(cids), len(vids)
    out = {k: np.zeros(shape, np.float32) for k in FEATURES}
    valid_pair = cvec.any(axis=1)[:, None] & vvec.any(axis=1)[None, :] & (cids[:, None] != vids)
    out["duel_item_cos"] = cvec @ vvec.T
    known = np.flatnonzero((hids > 0) & hvec.any(axis=1))
    # np.unique emits ascending item IDs. Ties between equally similar anchors
    # are therefore resolved by ID and do not depend on order inside the old window.
    _, first = np.unique(hids[known], return_index=True)
    positions = known[first]
    for old in (False, True):
        selected = positions[(positions >= RECENT) == old]
        if not selected.size:
            continue
        ids = hids[selected]
        cs = (cvec @ hvec[selected].T)[:, None, :]
        vs = (vvec @ hvec[selected].T)[None, :, :]
        available = (valid_pair[:, :, None] & (cids[:, None, None] != ids)
                     & (vids[None, :, None] != ids))
        if old:
            anchor = available & (cs >= .85)
            denom = np.maximum(anchor.sum(axis=2), 1)
            out["duel_old_overlap"] = (anchor & (vs >= .85)).sum(axis=2) / denom
            difference = cs - vs
            best = np.where(anchor, cs, -2.).argmax(axis=2)
            gap = np.take_along_axis(difference, best[:, :, None], axis=2)[:, :, 0]
            out["duel_old_anchor_gap"] = np.where(anchor.any(axis=2), gap, 0.)
            out["duel_old_mean_gap"] = np.where(anchor, difference, 0.).sum(axis=2) / denom
        else:
            best = np.where(available, vs, -2.).argmax(axis=2)
            gap = np.take_along_axis(vs - cs, best[:, :, None], axis=2)[:, :, 0]
            supported = available.any(axis=2)
            out["duel_recent_available"] = supported
            out["duel_recent_victim_gap"] = np.where(supported, gap, 0.)
    return {k: np.round(np.asarray(v, dtype=np.float32), 3) for k, v in out.items()}


def materialize(output):
    paths = sorted((VAL / "impressions").glob("*.parquet"))
    ranks = ranks_and_flags(paths)
    book = vectors(VAL)
    feed = ranks["feed_id"].to_numpy()
    items = ranks["item_id"].to_numpy()
    feeds, starts, sizes = np.unique(feed, return_index=True, return_counts=True)
    position = np.repeat(sizes, sizes) + 1 - ranks["r02"].to_numpy()
    old = ranks["raw_old_only"].to_numpy().astype(bool)
    spans = {int(f): slice(st, st+n) for f, st, n in zip(feeds, starts, sizes)}
    rows, counts, nfeeds = [], np.zeros(3, int), np.zeros(3, int)
    columns = ["feed_id", "timestamp", "item_id", "item_id__embedding_idx",
               "history__item_id", "history__item_id__embedding_idx"]
    for index, path in enumerate(paths):
        shard = []
        for fid, timestamp, ids, ix, history, hx in pl.read_parquet(path, columns=columns).iter_rows():
            span = spans.get(fid)
            if span is None:
                continue
            c = np.flatnonzero(old[span] & (position[span] > 10))
            if not c.size:
                continue
            v = np.flatnonzero(position[span] <= 10)
            ids = np.asarray(ids, np.int32)
            order = np.argsort(ids)
            ids = ids[order]
            if len(v) != 10 or not np.array_equal(ids, items[span]):
                raise ValueError("Invalid slate keys or top-10 positions")
            cv, _ = retrieve(book, np.asarray(ix)[order])
            hv, _ = retrieve(book, np.asarray(hx)[:256])
            geo = features(ids[c], ids[v], cv[c], cv[v], np.asarray(history)[:256], hv)
            count = len(c) * len(v)
            wave = int(timestamp > FIT_END) + int(timestamp > TUNE_END)
            counts[wave] += count
            nfeeds[wave] += 1
            shard.append(pl.DataFrame({
                "feed_id": np.full(count, fid, np.int32),
                "challenger_id": np.repeat(ids[c], len(v)), "incumbent_id": np.tile(ids[v], len(c)),
                **{k: values.ravel() for k, values in geo.items()},
            }))
        if shard:
            rows.append(pl.concat(shard).rechunk())
        if index % 16 == 15:
            print(f"Read {index+1}/{len(paths)} shards", flush=True)
    frame = pl.concat(rows).sort(PAIR_KEYS)
    if counts[0] != 1_094_000 or counts.sum() != len(frame) or frame.select(PAIR_KEYS).n_unique() != len(frame):
        raise ValueError("Unexpected pair coverage")
    if not np.isfinite(frame.select(FEATURES).to_numpy()).all():
        raise ValueError("Missing paired geometry inputs")
    output.parent.mkdir(exist_ok=True, parents=True)
    temp = output.with_suffix(".partial")
    frame.write_parquet(temp, compression="zstd", compression_level=7)
    temp.replace(output)
    report = {"fit_early_late_pairs": counts.tolist(), "fit_early_late_feeds": nfeeds.tolist(),
              "rows": len(frame), "size_bytes": output.stat().st_size,
              "features": FEATURES, "pair_key_order": PAIR_KEYS, "precision": 0.001, "sha256": digest(output)}
    (HERE / "geometry.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=WORK / "geometry.parquet")
    materialize(parser.parse_args().output)

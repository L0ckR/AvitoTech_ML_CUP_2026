"""Stage the exact full slates behind the frozen positive/negative export."""

from pathlib import Path
import json
import numpy as np
import polars as pl
from ..order_selected_r02.data import canonical, torch as torch, digest, write
from ..market.graph import RAW_TRAIN, embeddings
from ..bracketed_choices.native import CACHE as PRIOR_CACHE, groups
from ..shared_assortment.stage import FILES
from ..witness_choice.stage import WORK as WITNESS
from ..paired_response_transfer.run import WORK as SOURCE, HERE as COEF
from features import candidate_features

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-paired-response-r02")
PAIRS = SOURCE / "r02-pairs.parquet"
paths = {int(Path(p).name.split("-")[1]): Path(p) for p in FILES}


def prep():
    WORK.mkdir(parents=True, exist_ok=True)
    stage = WORK / "stage"
    stage.mkdir(exist_ok=True)
    files = pl.read_parquet(PAIRS, columns=["feed_id"]).unique()
    fids = files["feed_id"].implode()
    bank = embeddings(RAW_TRAIN)
    cp = canonical.load_state(42)
    desired = [
        "feed_id",
        "item_id",
        "pos",
        *[k for k in cp["feature_names"] if not k.startswith("item_")],
    ]
    for job, (shards, fold) in enumerate(groups()):
        raw = stage / f"raw-{job:02}.parquet"
        feat = stage / f"features-{job:02}.parquet"
        if feat.exists():
            continue
        if not raw.exists():
            d = (
                pl.scan_parquet([paths[i] for i in shards])
                .filter(pl.col("feed_id").is_in(fids))
                .collect()
            )
            assert d["feed_id"].n_unique() == len(d)
            tmp = raw.with_suffix(".partial")
            d.write_parquet(tmp, compression="lz4")
            tmp.replace(raw)
        z = candidate_features(raw, bank).select(desired)
        tmp = feat.with_suffix(".partial")
        z.write_parquet(tmp, compression="lz4")
        tmp.replace(feat)
        if job % 8 == 7:
            print("features", job + 1, flush=True)
    print("features complete", len(groups()), flush=True)


def build():
    stage = WORK / "stage"
    pairs = pl.read_parquet(PAIRS)
    ro = pl.read_parquet(WITNESS / "production/roster.parquet")
    p = canonical.load_state(42)
    datasets = []
    key_frames = []
    lookup = {}
    sizes = {}
    for job, (shards, fold) in enumerate(groups()):
        raw = stage / f"raw-{job:02}.parquet"
        feat = stage / f"features-{job:02}.parquet"
        ref = (
            canonical.PRIOR
            if fold is None
            else PRIOR_CACHE / f"prior-except-{fold}.parquet"
        )
        df = pl.read_parquet(feat)
        mask = df["item_id"].unique().implode()
        prior = pl.scan_parquet(ref).filter(pl.col("item_id").is_in(mask)).collect()
        d = canonical.FeedData(
            canonical.RAW,
            history_limit=256,
            features=df,
            feature_names=p["feature_names"],
            prior_table=prior,
            files=[raw],
        )
        d.set_normalization(p["normalization"])
        num = len(datasets)
        datasets.append(d)
        off = d.offsets
        lens = np.diff(off)
        f = d.feeds["feed_id"].to_numpy()
        slots = np.arange(len(d.keys), dtype="i4") - np.repeat(off[:-1], lens).astype(
            "i4"
        )
        key_frames.append(
            d.keys.with_columns(
                pl.Series("slot", slots),
                pl.Series("occ", d.positions.numpy().astype("i2")),
                pl.Series("label", d.targets.numpy().astype("i1")),
            )
        )
        for j, feed in enumerate(f):
            lookup[int(feed)] = (num, j)
            sizes[int(feed)] = lens[j]
    keys = pl.concat(key_frames)
    assert not keys.select("feed_id", "item_id", "occ").is_duplicated().any()
    assert set(lookup) == set(pairs["feed_id"].to_numpy())
    for v, lab in [("positive", 1), ("negative", 0)]:
        cols = dict(
            item_id=v + "_id", occ=v + "_pos", slot=v + "_slot", label=v + "_label"
        )
        pairs = pairs.join(
            keys.rename(cols),
            on=["feed_id", v + "_id", v + "_pos"],
            how="left",
            validate="m:1",
            maintain_order="left",
        )
        assert (
            pairs[v + "_slot"].null_count() == 0 and (pairs[v + "_label"] == lab).all()
        )
    pairs = pairs.sort("feed_id", "positive_sorted_slot", "negative_sorted_slot")
    f = pairs["feed_id"].to_numpy()
    st = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]
    of = np.r_[st, len(pairs)]
    feed = f[st]
    assert len(feed) == 45001 and len(pairs) == 458271
    loc = np.asarray([lookup[k] for k in feed], dtype="i4")
    size = np.asarray([sizes[k] for k in feed], dtype="i4")
    source = ro.filter(pl.col("feed_id").is_in(pl.Series(feed).implode())).sort(
        "feed_id"
    )
    np.testing.assert_array_equal(feed, source["feed_id"].to_numpy())
    mass = pairs["pair_mass"].to_numpy()
    un = np.add.reduceat(mass.astype("f8"), st)
    np.testing.assert_allclose(un, 1, atol=1e-6, rtol=0)
    weights = {
        arm: pairs[k].to_numpy().copy()
        for arm, k in [("true", "true_weight"), ("shuffled", "shuffled_weight")]
    }
    weights["ordinary"] = np.ones(len(pairs), "f4")
    np.testing.assert_array_equal(
        np.sort(weights["true"]), np.sort(weights["shuffled"])
    )
    coef = json.loads((COEF / "sources.json").read_text())
    np.testing.assert_allclose(
        np.quantile(weights["true"], [0, 0.1, 0.5, 0.9, 0.99, 1]),
        coef["ratio_quantiles"],
        atol=1e-6,
    )
    eff = {
        k: mass * v / (np.sum(mass.astype("f8") * v) / len(feed))
        for k, v in weights.items()
    }
    within = np.maximum.reduceat(weights["true"], st) - np.minimum.reduceat(
        weights["true"], st
    )
    audit = dict(
        export_sha256=digest(PAIRS),
        source_parameters_sha256=digest(COEF / "sources.json"),
        feeds=len(feed),
        pairs=len(pairs),
        candidates=len(keys),
        distinct_users=source["user_id"].n_unique(),
        slates_with_varying_pair_weight=int((within > 1e-5).sum()),
        max_mass_error=float(np.max(np.abs(un - 1))),
        history_limit=256,
        full_list_sizes=[int(v) for v in np.quantile(size, [0, 0.5, 1])],
        max_source_timestamp=source["timestamp"].max(),
        arm_total={k: float(v.sum(dtype="f8")) for k, v in eff.items()},
        pairs_per_slate=np.quantile(np.diff(of), [0, 0.5, 0.9, 1]).tolist(),
        frozen_weight_quantiles=coef["ratio_quantiles"],
    )
    write(HERE / "inputs.json", audit)
    return dict(
        shards=datasets,
        loc=loc,
        n=size,
        feed=feed,
        offsets=of,
        positive=pairs["positive_slot"].to_numpy(),
        negative=pairs["negative_slot"].to_numpy(),
        weight=eff,
    )


if __name__ == "__main__":
    prep()

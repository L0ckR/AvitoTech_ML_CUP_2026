"""Replay legal chronological target expansion before the archived long-feed specialization."""

from pathlib import Path
import sys

import numpy as np
import polars as pl

from ..order_selected_r02 import data as inputs
from ..order_selected_r02.run import scores, val_source
from ..r02_tuning.run import setup
from ....neural_fulltrain_20261117 import compare

# The archived training entry point uses a flat import when packaged on Kaggle.
sys.modules.setdefault("compare", compare)
from ...randomized_refit.fit_refit import run_updates, tensor_hash  # noqa: E402

torch = inputs.torch
canonical = inputs.canonical
HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-full-target-supervision")
N_SOURCE = 10040
N_SMALL = 3940
STEPS = 247
SEEDS = (42, 666)
KEYS = ["feed_id", "item_id"]


def prepare_source(initial, held_users, n_source=N_SOURCE, cache=WORK):
    pairs = pl.read_parquet(canonical.HERE / "pairs.parquet").sort("selected_feed_id")
    assert inputs.digest(canonical.HERE / "pairs.parquet") == canonical.PAIRS_SUM
    ix = np.sort(
        np.random.default_rng(40117).choice(len(pairs), n_source, replace=False)
    )
    r = pairs[ix].sort("selected_feed_id")
    assert r["selected_size"].min() >= 120
    assert not np.intersect1d(
        r["selected_user_id"].to_numpy(), held_users[held_users > 0]
    ).size
    inputs.priors()
    pieces = {}
    feat_cols = [k for k in initial["feature_names"] if not k.startswith("item_")]
    for n in sorted(r["selected_shard"].unique()):
        wanted = r.filter(pl.col("selected_shard") == n)["selected_feed_id"].implode()
        raw_path = inputs.SOURCE[n]
        dest = cache / f"src-{n}.parquet"
        feats = cache / f"num-{n}.parquet"
        raw = (
            pl.scan_parquet(raw_path).filter(pl.col("feed_id").is_in(wanted)).collect()
        )
        raw.write_parquet(dest, compression="lz4")
        num = (
            pl.scan_parquet(canonical.FEATURES / "train" / raw_path.name)
            .filter(pl.col("feed_id").is_in(wanted))
            .select(*KEYS, "pos", *feat_cols)
            .collect()
        )
        num.write_parquet(feats, compression="lz4")
        group = n if n in inputs.PRIOR_SOURCE_INDICES else 1000 + n % 6
        pieces.setdefault(group, []).append((dest, feats))
    blocks = []
    loc = {}
    for grp, parts in sorted(pieces.items()):
        num = pl.read_parquet([f for _, f in parts])
        prior_path = (
            inputs.WORK / f"prior-excluding-{grp}.parquet"
            if grp < 1000
            else canonical.PRIOR
        )
        pri = (
            pl.scan_parquet(prior_path)
            .filter(pl.col("item_id").is_in(num["item_id"].unique().implode()))
            .collect()
        )
        d = canonical.FeedData(
            canonical.RAW,
            history_limit=256,
            features=num,
            prior_table=pri,
            feature_names=initial["feature_names"],
            files=[x for x, _ in parts],
        )
        n = np.diff(d.offsets)
        p = np.add.reduceat(d.targets.numpy(), d.offsets[:-1])
        for j, row in enumerate(d.feeds.iter_rows(named=True)):
            loc[row["feed_id"]] = (
                len(blocks),
                j,
                int(n[j]),
                int(p[j]),
                row["timestamp"],
                row["user_id"],
            )
        blocks.append(d)
    values = np.array([loc[f] for f in r["selected_feed_id"]], dtype="i8")
    assert len(loc) == n_source
    np.testing.assert_array_equal(
        values[:, 2:],
        r.select(
            *["selected_" + k for k in ["size", "positives", "timestamp", "user_id"]]
        ).to_numpy(),
    )
    return blocks, values[:, :2], r


def plan(all_ids, fit, seed, steps=STEPS):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < steps * 32:
        p = rng.permutation(all_ids)
        out.extend(p[np.isin(p, fit)].tolist())
    result = np.array(out[: steps * 32])
    np.testing.assert_array_equal(np.unique(result), np.sort(fit))
    return result


def main():
    WORK.mkdir(exist_ok=True)
    canonical.set_libraries("cuda")
    z = setup()
    d, held, raw = val_source(canonical.load_state(42))
    np.testing.assert_array_equal(
        d.feeds["feed_id"].to_numpy(), z["data"].feeds["feed_id"].to_numpy()
    )
    assert d.positions is None
    raw.drop("idx").write_parquet(WORK / "keys.parquet")
    assert raw.drop("idx").equals(pl.read_parquet(inputs.WORK / "keys.parquet"))
    ids = z["final_train"]
    meta = (
        d.feeds[ids].with_columns(pl.Series("index", ids)).sort("timestamp", "feed_id")
    )
    ids = meta["index"].to_numpy()
    assert (
        len(ids) == 7533
        and d.feeds[ids]["timestamp"].max() < d.feeds[held]["timestamp"].min()
    )
    assert len(np.intersect1d(ids, held)) == 0
    early = ids[:N_SMALL]
    del z
    all_users = d.feeds[held]["user_id"].to_numpy()
    assert not np.intersect1d(all_users[all_users > 0], meta["user_id"].to_numpy()).size
    blocks, loc, r = prepare_source(canonical.load_state(42), all_users)
    assert r["selected_timestamp"].max() < meta["timestamp"].min()
    card = dict(
        small=N_SMALL,
        expanded=len(ids),
        common_source=N_SOURCE,
        steps=STEPS,
        source_rows=int(r["selected_size"].sum()),
        source_roster_sha256=tensor_hash(r["selected_feed_id"]),
        small_rows=int(np.diff(d.offsets)[early].sum()),
        large_rows=int(np.diff(d.offsets)[ids].sum()),
        small_last_timestamp=int(d.feeds[early]["timestamp"].max()),
        large_last_timestamp=int(meta["timestamp"].max()),
        small_roster_sha256=tensor_hash(d.feeds[early]["feed_id"]),
        large_roster_sha256=tensor_hash(meta["feed_id"]),
        zero_known_heldout_buyer_overlaps=True,
        train={},
    )
    for seed in SEEDS:
        anchor = canonical.TEACHER / f"seed-{seed}/pretrained.pt"
        state = torch.load(anchor, map_location="cpu", weights_only=True)
        for data in [d, *blocks]:
            data.set_normalization(state["normalization"])
        production_plan = canonical.batch_plan(r, seed)
        for arm, fit in [("small", early), ("large", ids)]:
            tag = f"{arm}-{seed}"
            print("training", tag, flush=True)
            m = canonical.model_from(state, "cuda")
            fp = plan(ids, fit, seed)
            rec = run_updates(m, d, fp, seed, "cuda")
            np.save(WORK / f"before-{tag}.npy", scores(m, d, held, raw))
            rec2 = canonical.fit(
                m,
                blocks,
                loc,
                production_plan,
                "cuda",
                seed,
                8,
                expected_feeds=N_SOURCE,
            )
            np.save(WORK / f"after-{tag}.npy", scores(m, d, held, raw))
            card["train"][tag] = dict(
                clean=rec, source=rec2, checkpoint=inputs.digest(anchor)
            )
            inputs.write(HERE / "training.json", card)
            del m
        cs = [card["train"][f"{k}-{seed}"] for k in ["small", "large"]]
        assert (
            cs[0]["clean"]["applied_dropout_seed_sha256"]
            == cs[1]["clean"]["applied_dropout_seed_sha256"]
        )
        assert cs[0]["source"]["plan_sha256"] == cs[1]["source"]["plan_sha256"]
    print("training complete", flush=True)


if __name__ == "__main__":
    main()

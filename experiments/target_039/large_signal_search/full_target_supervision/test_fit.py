"""Train the deployment-dose comparison from clean pretraining; infer complete long test slates."""

import json
import numpy as np
import polars as pl

from .run import (
    SEEDS,
    KEYS,
    HERE,
    WORK,
    canonical,
    inputs,
    prepare_source,
    plan,
    run_updates,
    tensor_hash,
    torch,
)
from ..order_selected_r02.run import scores
from ...position_permutation.refit.gate120 import predict as long
from ..choice_expert.evaluate import FIT_END

RELEASE = WORK / "test"
N_SOURCE = 19223


def main():
    RELEASE.mkdir(exist_ok=True, parents=True)
    canonical.set_libraries("cuda")
    initial = canonical.load_state(42)
    val, _ = canonical.prepare_validation(initial)
    test = canonical.FeedData(
        long.TEST,
        history_limit=256,
        features=canonical.FEATURES / "test",
        prior_table=canonical.PRIOR,
        feature_names=initial["feature_names"],
    )
    assert val.positions is None and test.positions is None and test.targets is None
    sizes = np.diff(test.offsets)
    use = np.flatnonzero(sizes >= 120)
    row = np.concatenate([np.arange(test.offsets[j], test.offsets[j + 1]) for j in use])
    key = test.keys[row].with_columns(pl.Series("idx", row)).sort(KEYS)
    k = key.select(KEYS)
    assert (len(use), len(k)) == (9559, 2002838)
    template = (
        pl.scan_parquet(long.TEST / "sample_submission.parquet")
        .select(KEYS)
        .filter(pl.len().over("feed_id") >= 120)
        .sort(KEYS)
        .collect()
    )
    assert k.cast(template.schema).equals(template)
    k.write_parquet(RELEASE / "keys.parquet")
    meta = val.feeds.with_row_index("idx").sort("timestamp", "feed_id")
    full = meta["idx"].to_numpy()
    early = meta.filter(pl.col("timestamp") <= FIT_END)["idx"].to_numpy()
    assert len(early) == 7543 and len(full) == 14423 and len(val.keys) == 1389971
    assert val.feeds["timestamp"].max() < test.feeds["timestamp"].min()
    blocks, loc, pairs = prepare_source(
        initial, val.feeds["user_id"].to_numpy(), N_SOURCE, RELEASE
    )
    assert pairs["selected_timestamp"].max() < val.feeds["timestamp"].min()
    assert pairs["selected_feed_id"].n_unique() == N_SOURCE
    test_users = test.feeds.filter(pl.col("user_id") > 0)["user_id"].to_numpy()

    def overlaps(v):
        return int(len(np.intersect1d(test_users, v)))

    receipt = dict(
        large=len(full),
        small=len(early),
        clean_steps=472,
        clean_visits=15104,
        source=N_SOURCE,
        source_rows=int(pairs["selected_size"].sum()),
        clean_train_known_users_also_in_later_test=overlaps(
            val.feeds["user_id"].to_numpy()
        ),
        production_known_users_also_in_later_test=overlaps(
            pairs["selected_user_id"].to_numpy()
        ),
        train_max_time=int(val.feeds["timestamp"].max()),
        test_min_time=int(test.feeds["timestamp"].min()),
        small_roster_hash=tensor_hash(val.feeds[early]["feed_id"]),
        large_roster_hash=tensor_hash(val.feeds[full]["feed_id"]),
        production_roster=tensor_hash(pairs["selected_feed_id"]),
        keys=inputs.digest(RELEASE / "keys.parquet"),
        models={},
    )
    common, card = long.load_selected(2026)
    longkeys, sc = long.score_seed(test, use, common, "cuda")
    assert longkeys.equals(k)
    np.save(RELEASE / "common-2026.npy", sc)
    receipt["common2026"] = dict(
        checkpoint=card["weight_sha256"],
        ranks=inputs.digest(RELEASE / "common-2026.npy"),
    )
    for seed in SEEDS:
        path = canonical.TEACHER / f"seed-{seed}/pretrained.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        for d in [val, test, *blocks]:
            d.set_normalization(state["normalization"])
        src_plan = canonical.batch_plan(pairs, seed)
        archive = json.loads(
            (canonical.OUT / f"training-{seed}-selected.json").read_text()
        )
        for arm, fit in [("small", early), ("large", full)]:
            name = f"{arm}-{seed}"
            print("training", name, flush=True)
            m = canonical.model_from(state, "cuda")
            seq = plan(full, fit, seed, 472)
            rec = run_updates(m, val, seq, seed, "cuda")
            assert (
                rec["unique_fit_feeds"] == len(fit) and rec["observed_feeds"] == 15104
            )
            rec2 = canonical.fit(
                m, blocks, loc, src_plan, "cuda", seed, 8, expected_feeds=N_SOURCE
            )
            assert rec2["plan_sha256"] == archive["plan_sha256"]
            weights = RELEASE / f"{name}.pt"
            torch.save(m.cpu().state_dict(), weights)
            m.cuda()
            np.save(RELEASE / f"{name}.npy", scores(m, test, use, key))
            receipt["models"][name] = dict(
                checkpoint=inputs.digest(path),
                clean=rec,
                source=rec2,
                weights=inputs.digest(weights),
                prediction=inputs.digest(RELEASE / f"{name}.npy"),
            )
            inputs.write(HERE / "test-training.json", receipt)
            del m
        vals = [receipt["models"][f"{a}-{seed}"] for a in ("small", "large")]
        assert (
            vals[0]["clean"]["applied_dropout_seed_sha256"]
            == vals[1]["clean"]["applied_dropout_seed_sha256"]
        )
        assert vals[0]["source"]["plan_sha256"] == vals[1]["source"]["plan_sha256"]
    print("completed", flush=True)


if __name__ == "__main__":
    main()

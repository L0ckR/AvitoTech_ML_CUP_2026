"""Independently verify the fixed randomized-refit suffix from raw local artifacts."""

import argparse
import ast
import base64
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LOCAL = Path("/tmp/avito-fulltrain")
KEYS = ["feed_id", "item_id"]
SEEDS = (666, 42)
ARMS = {"control": (1790110848, 7543), "expanded": (1790254208, 12027)}
STEPS, BATCH, VISITS = 472, 32, 15104
ROWS, FEEDS, GATE = 243348, 2396, 641
CODE_SHA = "dd7c8f4382103cfbfb05bcbb4045e4555bd96fe48a1e9cf1b07f53e979b18e14"
SID = ROOT / "solution/sid-next-item-20261118/per_feed.parquet"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def array_sha(values):
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def bundle(path):
    if sha(path) != CODE_SHA:
        raise ValueError("Expected exact paired-pilot submitted script")
    script = ast.parse(path.read_text())
    sources = ast.literal_eval(script.body[0].value)
    sid = base64.b64decode(ast.literal_eval(script.body[1].value), validate=True)
    hashes = {name: hashlib.sha256(value.encode()).hexdigest() for name, value in sources.items()}
    hashes["sid-policy.parquet"] = hashlib.sha256(sid).hexdigest()
    build = json.loads(sources["build.json"])
    if hashes["sid-policy.parquet"] != build["sid_policy_sha256"]:
        raise ValueError("The bundled SID data do not match the sealed file")
    return hashes, build, pl.read_parquet(io.BytesIO(sid))


def raw_inputs(impressions):
    all_rows = pl.scan_parquet(sorted(impressions.glob("*.parquet")))
    ordered = all_rows.select("feed_id", "timestamp", "user_id").sort("timestamp", "feed_id").collect()
    fit_sizes = [(ordered["timestamp"] <= cut).sum() for cut, _ in ARMS.values()]
    if fit_sizes != [7543, 12027] or len(ordered) != 14423 or ordered["feed_id"].n_unique() != len(ordered):
        raise ValueError("Unexpected official full feed coverage or temporal cuts")
    late = all_rows.filter(pl.col("timestamp") > ARMS["expanded"][0])
    labels = (
        late.select(*KEYS, "target").explode("item_id", "target").with_columns(
            pl.col(KEYS).cast(pl.Int64), pl.col("target").cast(pl.Int8), pl.lit(False).alias("tuning")
        ).sort(KEYS).collect()
    )
    meta = late.select("feed_id", "timestamp", "user_id").sort("feed_id").collect().with_columns(
        pl.col("feed_id").cast(pl.Int64),
        pl.when(pl.col("user_id") > 0).then(pl.col("user_id").cast(pl.Int64))
        .otherwise(-pl.col("feed_id").cast(pl.Int64) - 1).alias("user_cluster"),
    )
    if (
        len(labels) != ROWS or len(meta) != FEEDS or any(labels.null_count().row(0))
        or labels.select(pl.struct(KEYS).n_unique()).item() != ROWS or not labels["target"].is_in([0, 1]).all()
    ):
        raise ValueError("Incomplete or inconsistent labels on the temporal suffix")
    feed = labels["feed_id"].to_numpy()
    caps = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1, len(labels)]
    if not np.array_equal(feed[caps[:-1]], meta["feed_id"].to_numpy()):
        raise ValueError("Suffix metadata is not aligned to candidate groups")
    return ordered, labels, meta, [slice(start, stop) for start, stop in zip(caps[:-1], caps[1:])]


def check_predictions(path, expected, allow_superset=False):
    cols = [*KEYS, "target", "tuning", "score"]
    table = pl.scan_parquet(path).select(cols).with_columns(pl.col(KEYS).cast(pl.Int64))
    if allow_superset:
        table = table.join(expected.select(KEYS).lazy(), on=KEYS, how="semi")
    table = table.sort(KEYS).collect()
    if (
        not table.select(expected.columns).equals(expected, null_equal=False)
        or table["score"].dtype != pl.Float32 or not table["score"].is_finite().fill_null(False).all()
    ):
        raise ValueError(f"Wrong candidate coverage, score, labels, or suffix flag in {path}")
    return table["score"].to_numpy()


def ordinal(values):
    """Convert to descending preference; key ordering supplies ascending item ID on ties."""
    rank = np.empty(len(values), dtype=np.int32)
    rank[np.argsort(-values, kind="stable")] = np.arange(len(values), 0, -1)
    return rank


def rank_ensemble(scores, slices):
    return np.concatenate([ordinal(sum(ordinal(v[sl]) for v in scores)) for sl in slices])


def values_ndcg(points, labels, slices):
    discount = 1.0 / np.log2(2 + np.arange(max(sl.stop - sl.start for sl in slices)))
    # Accumulate in ranked-position order, including zero gains. This mirrors
    # the summation order used in the competition while sorting feed by feed.
    gains = np.empty_like(points, dtype=np.float64)
    starts = np.asarray([sl.start for sl in slices])
    for sl in slices:
        order = np.argsort(-points[sl], kind="stable")
        gains[sl] = labels[sl][order] * discount[:len(order)]
    positives = np.add.reduceat(labels, starts, dtype=np.int64)
    ideal = np.r_[0.0, discount.cumsum()][positives]
    return np.divide(np.add.reduceat(gains, starts), ideal, out=np.ones(len(slices)), where=ideal > 0)


def planned_feeds(ordered, arm, seed):
    cut, count = ARMS[arm]
    times = ordered["timestamp"].to_numpy()
    larger = np.flatnonzero(times <= ARMS["expanded"][0])
    rng = np.random.default_rng(seed)
    orders = []
    for remaining in range(VISITS, 0, -count):
        pool = rng.permutation(larger)
        orders.append(pool[times[pool] <= cut][:remaining])
    return np.concatenate(orders), [len(pass_) for pass_ in orders]


def verify_fit(runs, arm, seed, ordered, labels, build):
    directory = runs / arm / f"seed-{seed}"
    receipt = json.loads((directory / "run.json").read_text())
    visits_file = directory / "fit-occurrences.parquet"
    prediction_file = directory / "validation_predictions.parquet"
    plan, passes = planned_feeds(ordered, arm, seed)
    allowed = ARMS[arm][1]
    feed_ids = ordered["feed_id"].to_numpy()[plan]
    dropout = array_sha(seed * 100000 + np.arange(1, STEPS + 1))
    expected = {
        "state": "completed", "seed": seed, "arm": arm, "anchor_sha256": build["anchors"][str(seed)],
        "dtype": "float32", "actual_lr": .0001, "actual_steps": STEPS, "planned_steps": STEPS,
        "observed_feeds": VISITS, "unique_fit_feeds": allowed, "suffix_feeds": FEEDS, "suffix_candidates": ROWS,
        "suffix_label_sha256": build["suffix_label_sha256"], "ordered_feed_sha256": array_sha(feed_ids),
        "planned_dropout_seed_sha256": dropout, "applied_dropout_seed_sha256": dropout,
        "fit_occurrences_sha256": sha(visits_file), "validation_sha256": sha(prediction_file),
        "output_model_sha256": sha(directory / "model.pt"), "feed_pass_sizes": passes,
    }
    mismatches = [field for field, value in expected.items() if receipt.get(field) != value]
    if mismatches or receipt["checkpoint_before_sha256"] == receipt["checkpoint_after_sha256"]:
        raise ValueError(f"Invalid optimizer and artifact provenance in {arm}/{seed}: {mismatches}")
    observed = pl.read_parquet(visits_file)
    if (
        len(observed) != VISITS or observed["feed_id"].n_unique() != allowed
        or set(observed["feed_id"]).intersection(labels["feed_id"])
        or int(observed["timestamp"].max()) > ARMS[arm][0]
        or not observed.select("feed_id", "timestamp").equals(ordered[plan].select("feed_id", "timestamp"))
        or not np.array_equal(observed["step"].to_numpy(), np.repeat(np.arange(1, STEPS + 1), BATCH))
    ):
        raise ValueError(f"Actual feed sequence or leaveout changed for {arm}/{seed}")
    return receipt


def statistics(before, after, groups):
    delta = after - before
    users, ids = np.unique(groups, return_inverse=True)
    sizes, sums = np.bincount(ids), np.zeros(len(users), dtype=np.float64)
    np.add.at(sums, ids, delta)
    effect = float(delta.mean())
    random = np.random.default_rng(666)
    draws = np.empty(5000)
    for start in range(0, len(draws), 100):
        sample = random.integers(len(users), size=(100, len(users)))
        draws[start:start + 100] = sums[sample].sum(axis=1) / sizes[sample].sum(axis=1)
    extreme = 0
    for start in range(0, 19999, 100):
        patterns = random.integers(0, 2, size=(min(100, 19999 - start), len(users)), dtype=np.int8)
        flip = (patterns.astype(np.float64)*2 - 1) @ sums / len(delta)
        extreme += np.count_nonzero(np.abs(flip) >= abs(effect) - 1e-15)
    return {
        "baseline_ndcg": float(before.mean()), "candidate_ndcg": float(after.mean()), "delta_ndcg": effect,
        "ci95": np.quantile(draws, [.025, .975]).tolist(), "p_signflip_two_sided": (1 + int(extreme))/20000,
        "feeds": len(delta), "user_clusters": len(users),
        "improved_feeds": int((delta > 0).sum()), "degraded_feeds": int((delta < 0).sum()),
    }


def tolerant_check(original, replay):
    if isinstance(replay, dict):
        if replay.keys() != original.keys():
            raise ValueError("Metric names differ between primary and independent evaluation")
        for name, value in replay.items():
            tolerant_check(original[name], value)
    elif isinstance(replay, (float, list)):
        np.testing.assert_allclose(replay, original, rtol=0, atol=1e-12)
    elif original != replay:
        raise ValueError(f"Non-numeric evaluation or count differs: {original} vs. {replay}")


def fixture_reference(flat, raw, meta, scores, compared):
    # The old scripts are imported only as a fixture cross-check.
    sys.path.insert(0, str(flat))
    from compare import ordinal as original_ordinal, independent_ensemble, per_feed_ndcg
    from pilot_assess import record

    feed, item, target = (raw[c].to_numpy() for c in (*KEYS, "target"))
    view = raw.select(KEYS)
    metrics = {"r02": compared["r02"].to_numpy(), "sid_incumbent": compared["sid_incumbent"].to_numpy()}
    for arm in ARMS:
        frames = [view.with_columns(pl.Series("score", scores[arm, seed])) for seed in SEEDS]
        for seed in SEEDS:
            ranks = original_ordinal(feed, item, scores[arm, seed])
            metrics[f"{arm}_{seed}"] = per_feed_ndcg(feed, target, ranks)[1]
        ndcg = per_feed_ndcg(feed, target, independent_ensemble(frames))[1]
        metrics[f"ensemble_{arm}"] = ndcg
        metrics[f"preserve_sid_{arm}"] = np.where(compared["sid_active"], metrics["sid_incumbent"], ndcg)
    old = meta.with_columns(*(pl.Series(k, v) for k, v in metrics.items()))
    for name, v in metrics.items():
        np.testing.assert_allclose(v, compared[name], atol=1e-12, rtol=0)
    return lambda a, b: record(old, a, b)


def replay(args):
    hashes, build, cached = bundle(args.script)
    ordered, labels, meta, slices = raw_inputs(args.impressions)
    suffix_seal = array_sha(labels.select(*KEYS, "target").to_numpy())
    if suffix_seal != build["suffix_label_sha256"]:
        raise ValueError("Raw validation labels differ from the pinned fit boundary")
    if sha(args.original / "campaign.json") != build["campaign_sha256"]:
        raise ValueError("Unexpected original r02 archive")
    for seed in SEEDS:
        if sha(args.original / f"seed-{seed}/pretrained.pt") != build["anchors"][str(seed)]:
            raise ValueError(f"Unexpected production anchor for seed {seed}")

    local_sid = pl.read_parquet(SID, columns=cached.columns).sort("feed_id")
    if not local_sid.equals(cached.sort("feed_id")):
        raise ValueError("Embedded SID scores differ from local published policy inputs")
    cached = cached.with_columns(pl.col("feed_id").cast(pl.Int64)).join(
        meta.select("feed_id"), on="feed_id", how="semi"
    ).sort("feed_id")
    if not cached["feed_id"].equals(meta["feed_id"]):
        raise ValueError("The local keyed SID source does not fully cover the heldout suffix")
    labels_array = labels["target"].to_numpy()
    rank = check_predictions(args.original / "ensemble-validation.parquet", labels, allow_superset=True)
    archived = [
        check_predictions(args.original / f"seed-{seed}/validation_predictions.parquet", labels, allow_superset=True)
        for seed in (666, 42, 2026)
    ]
    np.testing.assert_array_equal(rank_ensemble(archived, slices), rank)
    baseline = values_ndcg(rank, labels_array, slices)
    np.testing.assert_allclose(baseline, cached["r02"], rtol=0, atol=1e-12)
    active = np.array([51 <= sl.stop - sl.start <= 119 for sl in slices])
    if active.sum() != GATE:
        raise ValueError("Unexpected active SID gate size")
    incumbent = np.where(active, cached["deployment_behavioral"].to_numpy(), baseline)
    metrics = {"r02": baseline, "sid_incumbent": incumbent}

    source = args.fixture_objective if args.fixture_objective else args.download / "runs"
    runs, scores = {}, {}
    if not args.fixture_objective:
        journal = json.loads((args.download / "randomized-refit.json").read_text())
        if (
            (journal["state"], journal["phase"], journal["build"]) != ("completed", "completed", build)
            or json.loads((args.download / "source-hashes.json").read_text()) != hashes
            or any(sha(args.download / name) != hashes[name] for name in ("build.json", "protocol.json"))
        ):
            raise ValueError("Downloaded job does not match successful completion of pinned source")
    for seed in SEEDS:
        control, _ = planned_feeds(ordered, "control", seed)
        expanded, _ = planned_feeds(ordered, "expanded", seed)
        first_pass = expanded[:ARMS["expanded"][1]]
        common = ordered["timestamp"].to_numpy()[first_pass] <= ARMS["control"][0]
        np.testing.assert_array_equal(control[:ARMS["control"][1]], first_pass[common])
        runs[seed] = {}
        for arm in ARMS:
            if not args.fixture_objective:
                runs[seed][arm] = verify_fit(source, arm, seed, ordered, labels, build)
            path = source / arm / f"seed-{seed}/validation_predictions.parquet"
            scores[arm, seed] = check_predictions(path, labels, allow_superset=bool(args.fixture_objective))
            metrics[f"{arm}_{seed}"] = values_ndcg(scores[arm, seed], labels_array, slices)
        if not args.fixture_objective:
            for field in ("checkpoint_before_sha256", "applied_dropout_seed_sha256"):
                if runs[seed]["control"][field] != runs[seed]["expanded"][field]:
                    raise ValueError(f"Incomparable initial weights or RNG for paired seed {seed}")
    for arm in ARMS:
        score = rank_ensemble([scores[arm, seed] for seed in SEEDS], slices)
        values = values_ndcg(score, labels_array, slices)
        metrics[f"ensemble_{arm}"] = values
        metrics[f"preserve_sid_{arm}"] = np.where(active, incumbent, values)
    frame = meta.with_columns(*(pl.Series(k, v) for k, v in metrics.items()), pl.Series("sid_active", active))
    comparisons = {
        "expanded_vs_matched_control": ("ensemble_control", "ensemble_expanded"),
        "expanded_vs_r02": ("r02", "ensemble_expanded"),
        "control_vs_r02": ("r02", "ensemble_control"),
        "expanded_vs_current_sid": ("sid_incumbent", "ensemble_expanded"),
        "preserve_sid_expanded_vs_control": ("preserve_sid_control", "preserve_sid_expanded"),
        "preserve_sid_expanded_vs_current_sid": ("sid_incumbent", "preserve_sid_expanded"),
    }
    seed_pairs = {
        str(seed): {
            "expanded_vs_control": (f"control_{seed}", f"expanded_{seed}"),
            "expanded_vs_r02": ("r02", f"expanded_{seed}"),
            "expanded_vs_current_sid": ("sid_incumbent", f"expanded_{seed}"),
        } for seed in SEEDS
    }
    users = meta["user_cluster"].to_numpy()
    per_seed = {seed: {key: statistics(metrics[a], metrics[b], users) for key, (a, b) in pairs.items()}
                for seed, pairs in seed_pairs.items()}
    ensembles = {key: statistics(metrics[a], metrics[b], users) for key, (a, b) in comparisons.items()}
    suffix_report = {"feeds": FEEDS, "candidates": ROWS, "sid_active_feeds": GATE,
                     "suffix_label_sha256": suffix_seal, "after_timestamp": ARMS["expanded"][0]}
    if args.fixture_objective:
        if any(hashlib.sha256((args.flat / name).read_bytes()).hexdigest() != hashes[name]
               for name in ("compare.py", "joint_analysis.py", "pilot_assess.py")):
            raise ValueError("Fixture assessed by code different from the submitted scripts")
        original_record = fixture_reference(args.flat, labels, meta, scores, frame)
        for seed, pairs in seed_pairs.items():
            for key, (a, b) in pairs.items():
                tolerant_check(original_record(a, b), per_seed[seed][key])
        for key, (a, b) in comparisons.items():
            tolerant_check(original_record(a, b), ensembles[key])
    else:
        remote_report = json.loads((args.download / "comparison/report.json").read_text())
        original_per = pl.read_parquet(args.download / "comparison/per_feed.parquet").sort("feed_id")
        if remote_report["state"] != "completed" or not original_per.select(*meta.columns, "sid_active").equals(
            frame.select(*meta.columns, "sid_active")
        ):
            raise ValueError("Kaggle report incomplete or feed metadata differ")
        for metric in metrics:
            np.testing.assert_allclose(original_per[metric], frame[metric], atol=1e-12, rtol=0)
        for arm in ARMS:
            np.testing.assert_array_equal(original_per[f"preserve_sid_{arm}"].to_numpy()[active], incumbent[active])
        tolerant_check(remote_report["fixed_suffix"], suffix_report)
        tolerant_check(remote_report["per_seed"], per_seed)
        tolerant_check(remote_report["equal_seed_ensembles"], ensembles)
        expected_shas = {str(seed): {arm: runs[seed][arm]["validation_sha256"] for arm in ARMS} for seed in SEEDS}
        tolerant_check(remote_report["ranker_outputs"], expected_shas)
    result = {
        "state": "archive_fixture_verified" if args.fixture_objective else "independent_remote_replay_verified",
        "validation_scope": "One fixed chronological suffix; no test scores",
        "matches_all_reported_comparisons": True, "actual_training_audited": not bool(args.fixture_objective),
        "fixed_suffix": suffix_report, "per_seed": per_seed, "equal_seed_ensembles": ensembles,
        "sid_source_sha256": sha(SID), "packed_script_sha256": CODE_SHA,
        "score_files_sha256": {str(seed): {
            arm: sha(source / arm / f"seed-{seed}/validation_predictions.parquet") for arm in ARMS
        } for seed in SEEDS},
    }
    args.output.mkdir(parents=True, exist_ok=False)
    frame.write_parquet(args.output / "per_feed.parquet", compression="zstd")
    (args.output / "replay.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"state": result["state"], "fixed_suffix": suffix_report,
                      "primary": ensembles["expanded_vs_matched_control"],
                      "preserve_sid_vs_incumbent": ensembles["preserve_sid_expanded_vs_current_sid"]}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--download", type=Path, help="Completed original Kaggle output directory")
    source.add_argument("--fixture-objective", type=Path, help="Archived objective pilot runs directory")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--script", type=Path, default=LOCAL / "randomized-refit-039/run.py")
    cli.add_argument("--flat", type=Path, default=LOCAL / "randomized-refit-039-flat")
    cli.add_argument("--original", type=Path, default=LOCAL / "results/train-r02")
    cli.add_argument("--impressions", type=Path, default=Path("/tmp/avito-model-plan/real_val/impressions"))
    replay(cli.parse_args())

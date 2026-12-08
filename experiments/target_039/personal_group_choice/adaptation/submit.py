"""Apply the early-randomized group adapter to original r02 test ranks."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from evaluate import write_submission
from experiments.neural_fulltrain_20261117.compare import digest
from experiments.target_039.group_error_budget.inputs import UNKNOWN_CATEGORY
from experiments.target_039.personal_group_choice import features as feature
from experiments.target_039.personal_group_choice.train import order

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
TEST = Path("/tmp/avito-ml-cup-2026/neural-raw/test")
KEYS = ["feed_id", "item_id"]
SIDES = ["feed_id", "group_a", "group_b"]
R02 = ROOT / "solution/history-neural-fulltrain-r02/submission-ensemble.parquet"
OUT = ROOT / "solution/group-choice-adapted-r02/submission-group-choice-adapted-r02.parquet"
SCHEMA = {"feed_id": pl.Int32, "item_id": pl.Int32, "score": pl.Float32}


def check_permutations(frame, col, size_col):
    counts = frame.group_by("feed_id").agg(
        pl.len().alias("n"), pl.col(col).min().alias("first"), pl.col(col).max().alias("last"),
        pl.col(col).n_unique().alias("distinct"), pl.col(size_col).first().alias("size"),
    )
    if counts.filter((pl.col("first") != 1) | (pl.col("last") != pl.col("n")) |
                     (pl.col("n") != pl.col("distinct")) | (pl.col("n") != pl.col("size"))).height:
        raise ValueError(f"Incomplete rank permutation in {col}")


def rosters(path, ranks, vectors, centers):
    ids = ranks["feed_id"].unique().cast(pl.Int32)
    fields = [feature.ID, feature.CAT, feature.IX, *feature.FIELDS]
    rows = (pl.scan_parquet(str(path / "impressions/*.parquet"))
            .filter(pl.col("feed_id").is_in(ids.implode())).select("feed_id", *fields).explode(*fields)
            .with_columns(pl.col(KEYS).cast(pl.Int64)).collect())
    if len(rows) != len(ranks):
        raise ValueError("Raw impressions and base ranks contain different counts")
    rows = rows.join(ranks, on=KEYS, how="left", validate="1:1")
    if rows.null_count().to_numpy().any():
        raise ValueError("Base ranks or candidate fields missing")
    rows = rows.with_columns(*[
        ((pl.col(name).rank("average").over("feed_id") - .5) / pl.len().over("feed_id"))
        .cast(pl.Float32).alias(name) for name in feature.FIELDS
    ])
    ix = rows[feature.IX].to_numpy()
    cat = rows[feature.CAT].to_numpy().astype(np.int32)
    book = feature.build_code_lookup(ix, vectors, centers)
    node = feature.nodes(ix, rows["item_id"].to_numpy(), cat, book)
    valid_cat = (cat >= 0) & (cat < feature.NODES // 64)
    groups = np.where(node >= 0, node, np.where(valid_cat, feature.NODES + cat, UNKNOWN_CATEGORY))
    rows = rows.with_columns(pl.Series("group_key", groups)).sort("feed_id", "rank")
    source = rows.select(*KEYS, "rank", "feed_size", "group_key")
    heads = (rows.group_by("feed_id", "group_key", maintain_order=True)
             .agg(pl.col("rank", "item_id", feature.CAT, feature.IX, *feature.FIELDS).first(), pl.len().alias("size"))
             .filter(pl.col("rank").rank("ordinal").over("feed_id") <= 5)
             .sort("feed_id", "group_key").with_row_index("head"))
    return source, heads


def build_pairs(path, heads, sizes, vectors, centers):
    key = heads.select("feed_id", "group_key", "head")
    pairs = (key.rename({"group_key": "group_a", "head": "left"}).join(
        key.rename({"group_key": "group_b", "head": "right"}), on="feed_id")
        .filter(pl.col("group_a") < pl.col("group_b")).sort(SIDES))
    feeds, starts, counts = np.unique(pairs["feed_id"].to_numpy(), return_index=True, return_counts=True)
    history = feature.history_bank(path, set(feeds), vectors, centers)
    ix, cat, g = (heads[k].to_numpy() for k in (feature.IX, feature.CAT, "group_key"))
    left, right = (pairs[k].to_numpy() for k in ("left", "right"))
    own = np.empty((len(pairs), len(feature.NAMES)), dtype=np.float32)
    for fid, start, count in zip(feeds, starts, counts, strict=True):
        sl = slice(start, start + count)
        chosen, inverse = np.unique(np.r_[left[sl], right[sl]], return_inverse=True)
        valid = ix[chosen] >= 0
        embeddings = np.zeros((len(chosen), vectors.shape[1]), np.float32)
        embeddings[valid] = feature.unit(vectors[ix[chosen[valid]]])
        own[sl] = feature.pair_history(embeddings, g[chosen], cat[chosen], inverse[:count],
                                       inverse[count:], history[int(fid)], vectors)
    values = {"own_"+name: own[:, i] for i, name in enumerate(feature.NAMES)}
    for side, index in (("a", left), ("b", right)):
        for name, col in (("item", "item_id"), ("rank", "rank"), ("size", "size")):
            values[f"{name}_{side}"] = heads[col].to_numpy()[index]
    for name in feature.FIELDS:
        x = heads[name].to_numpy()
        values["common_"+name] = x[left] - x[right]
    if not np.isfinite(own).all():
        raise ValueError("Invalid candidate/history comparisons")
    return pairs.select(SIDES).hstack(pl.DataFrame(values)).join(sizes, on="feed_id", validate="m:1",
                                                             maintain_order="left")


def predict(source, heads, pairs, fitted):
    from .train import predict_pairs
    estimates = predict_pairs(pairs, fitted, arms=("signal",))["signal"]
    if len(estimates) != len(pairs) or not np.isfinite(estimates).all():
        raise ValueError("Invalid pair logits")
    # Apply precisely the signed mean over the other heads as in train.group_utility.
    scored = pairs.select(SIDES).with_columns(pl.Series("signal", estimates))
    utility = (pl.concat([scored.select("feed_id", pl.col("group_a").alias("group_key"), "signal"),
                          scored.select("feed_id", pl.col("group_b").alias("group_key"), -pl.col("signal"))])
               .group_by("feed_id", "group_key").agg(pl.col("signal").mean(), pl.len().alias("opponents")))
    utility = (heads.select("feed_id", "group_key").with_columns((pl.len().over("feed_id") - 1).alias("other"))
               .join(utility, on=["feed_id", "group_key"], how="left", validate="1:1"))
    if utility.filter(pl.col("opponents").fill_null(0) != pl.col("other")).height:
        raise ValueError("Incomplete or repeated group comparisons")
    utility = utility.select("feed_id", "group_key", pl.col("signal").fill_null(0.), pl.lit(True).alias("movable"))
    frame = (source.join(utility, on=["feed_id", "group_key"], how="left", validate="m:1", maintain_order="left")
             .with_columns(pl.col("movable").fill_null(False), pl.col("signal").fill_null(0.)))
    manifest = fitted[-1]
    neg_rank = order(frame, np.asarray(manifest["anchor"]), {"signal": manifest["strengths"]["signal"]})["signal"]
    ans = frame.with_columns(pl.Series("new_rank", -neg_rank))
    check_permutations(ans, "new_rank", "feed_size")
    if ans.filter(~pl.col("movable") & (pl.col("rank") != pl.col("new_rank"))).height:
        raise ValueError("Candidate outside the five selected groups was moved")
    bad = (ans.sort("feed_id", "group_key", "rank")
           .with_columns(pl.col("new_rank").diff().over("feed_id", "group_key").alias("step"))
           .filter(pl.col("step") <= 0))
    if len(bad):
        raise ValueError("Reversed two candidates of the same group")
    return ans


def parity():
    from experiments.target_039.group_error_budget.inputs import DEFAULT as group_archive
    from .train import WORK, load_adapter

    archived = pl.read_parquet(feature.WORK/"randomized.parquet").filter(
        (pl.col("wave") > 0) & (pl.col("donor_feed_id") >= 0))
    rng = np.random.default_rng(42021)
    ids = np.sort(rng.choice(archived["feed_id"].unique().sort().to_numpy(), 128, replace=False))
    old = archived.filter(pl.col("feed_id").is_in(ids)).sort(SIDES)
    candidates = (pl.scan_parquet(group_archive).filter(pl.col("feed_id").is_in(ids))
                  .select(*KEYS, "rank", "group_key", pl.len().over("feed_id").alias("feed_size")).collect())
    vectors, centers = feature.load_vectors(feature.VAL), np.load(feature.BOOK)["first"]
    rows, heads = rosters(feature.VAL, candidates.drop("group_key"), vectors, centers)
    if not rows.sort(KEYS).select(candidates.columns).equals(candidates.sort(KEYS)):
        raise ValueError("Raw validation group/rank reconstruction differs from archive")
    fresh = build_pairs(feature.VAL, heads, rows.select("feed_id", "feed_size").unique(), vectors, centers).sort(SIDES)
    id_cols = [*SIDES, "item_a", "item_b", "rank_a", "rank_b", "size_a", "size_b"]
    if not fresh.select(id_cols).equals(old.select(id_cols)):
        raise ValueError("Different validation head pairs")
    fields = ["own_"+c for c in feature.NAMES]+["common_"+c for c in feature.FIELDS]
    np.testing.assert_allclose(fresh.select(fields).to_numpy(), old.select(fields).to_numpy(), atol=1e-6, rtol=0)
    err = np.max(np.abs(fresh.select(fields).to_numpy() - old.select(fields).to_numpy()))
    replay = predict(rows, heads, fresh, load_adapter()).sort(KEYS)
    saved = (pl.scan_parquet(WORK/"predictions.parquet").filter(pl.col("feed_id").is_in(ids))
             .select(*KEYS, "signal").sort(KEYS).collect())
    if not replay.select(KEYS).equals(saved.select(KEYS)):
        raise ValueError("Validation inference and frozen predictions have different candidate IDs")
    np.testing.assert_array_equal(replay["new_rank"].to_numpy(), -saved["signal"].to_numpy())
    return {"unlabeled_validation_feeds": len(ids), "pairs": len(fresh),
            "largest_feature_difference": float(err), "identical_validation_ranks": len(saved)}


def test_inputs():
    release = json.loads((ROOT/"experiments/neural_fulltrain_20261117/public-result-r02.json").read_text())
    if digest(R02) != release["local_sha256"]:
        raise ValueError("Base test file differs from the original r02 ensemble")
    base = pl.read_parquet(R02).with_columns(pl.col(KEYS).cast(pl.Int64), pl.len().over("feed_id").alias("feed_size"))
    nfeeds = base["feed_id"].n_unique()
    if (len(base), nfeeds) != (2_904_806, 28_595):
        raise ValueError("Incorrect base test coverage")
    if not (base["score"] == base["score"].cast(pl.Int32)).all():
        raise ValueError("Expected original integer r02 scores")
    ranks = base.select(*KEYS, "feed_size",
                        (pl.col("feed_size").cast(pl.Int32) + 1 - pl.col("score").cast(pl.Int32)).alias("rank"))
    check_permutations(ranks, "rank", "feed_size")
    vectors, centers = feature.load_vectors(TEST), np.load(feature.BOOK)["first"]
    rows, heads = rosters(TEST, ranks, vectors, centers)
    pairs = build_pairs(TEST, heads, rows.select("feed_id", "feed_size").unique(), vectors, centers)
    return rows, heads, pairs


def export(output, inputs, fitted, feature_check):
    rows, heads, pairs = inputs
    ans = predict(rows, heads, pairs, fitted)
    pred = ans.select(*KEYS, (pl.col("feed_size").cast(pl.Int32) + 1 - pl.col("new_rank")).cast(pl.Float32).alias("score"))
    changed = ans.filter(pl.col("new_rank") != pl.col("rank"))
    template = TEST/"sample_submission.parquet"
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.with_suffix(".partial")
    write_submission(pred, template, stage)
    ready = pl.read_parquet(stage)
    if ready.schema != SCHEMA or not ready.select(KEYS).equals(pl.read_parquet(template, columns=KEYS)):
        raise ValueError("Submission schema or official template order differs")
    if not ready.with_columns(pl.col(KEYS).cast(pl.Int64)).sort(KEYS).equals(pred.sort(KEYS)):
        raise ValueError("Parquet roundtrip altered scores")
    stage.replace(output)
    report = {
        "file": str(output.relative_to(ROOT)), "sha256": digest(output), "bytes": output.stat().st_size,
        "base": str(R02.relative_to(ROOT)), "base_sha256": digest(R02), "template_sha256": digest(template),
        "model_manifest_sha256": digest(HERE/"models/manifest.json"),
        "rows": len(ready), "feeds": ready["feed_id"].n_unique(), "head_groups": len(heads), "pairs": len(pairs),
        "changed_feeds": changed["feed_id"].n_unique(), "changed_rows": len(changed),
        "new_top1_feeds": changed.filter(pl.col("new_rank") == 1).height,
        "feeds_with_new_top5_member": changed.filter((pl.col("new_rank") <= 5) & (pl.col("rank") > 5))["feed_id"].n_unique(),
        "feeds_with_new_top10_member": changed.filter((pl.col("new_rank") <= 10) & (pl.col("rank") > 10))["feed_id"].n_unique(),
        "test_schema": {k: str(v) for k, v in ready.schema.items()}, "input_replay": feature_check,
        "max_abs_shift": int((changed["new_rank"] - changed["rank"]).abs().max() or 0),
        "template_order_exact": True, "rank_permutation_per_feed": True, "within_group_order_preserved": True,
        "outside_first_five_group_slots_preserved": True, "public_ndcg": None,
    }
    (HERE/"submission.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-features-only", action="store_true")
    args = parser.parse_args()
    audit = parity()
    print("Validation feature parity", audit, flush=True)
    if not args.check_features_only:
        from .train import load_adapter
        print(json.dumps(export(OUT, test_inputs(), load_adapter(), audit), indent=2))

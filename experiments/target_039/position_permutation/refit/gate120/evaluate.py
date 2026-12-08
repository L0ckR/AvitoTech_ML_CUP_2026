"""Measure a whole-feed length gate using only validation scores outside each reference model's fit."""
import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import checked_scores, digest, ordinal, paired_bootstrap, per_feed_ndcg
from experiments.target_039.position_permutation.refit import evaluate as parent


HERE = Path(__file__).resolve().parent
ROOT = parent.ROOT
SID = ROOT / "solution/sid-next-item-20261118"
SID_RUNS = Path("/tmp/avito-fulltrain/sid-next-results/sid-next/runs/behavioral")
FULL_RUNS = Path("/tmp/avito-full-randomized-refit-results-v1/runs")
EXPANDED = Path("/tmp/avito-fulltrain/target-039-results/randomized-refit-039/runs/expanded")
EXPANDED_REPLAY = Path("/tmp/avito-fulltrain/randomized-refit-039-replay/per_feed.parquet")
SUFFIX_CUTOFF = 1790254208


def load_sid(base, meta, original, hashes):
    feed, item = (base[k].to_numpy() for k in parent.KEYS)
    manifest = json.loads((SID / "verification.json").read_text())["checked_scores"]
    old_total = sum(rank.astype(np.float64) for rank in original.values())
    score = 2 * old_total
    for seed in (42, 666):
        p = SID_RUNS / f"seed-{seed}/validation_predictions.parquet"
        hashes[f"behavioral_sid_{seed}"] = digest(p)
        assert hashes[f"behavioral_sid_{seed}"] == manifest[f"behavioral_{seed}"][p.name]
        f = checked_scores(p, base, labels=True)
        score += ordinal(feed, item, f["score"].to_numpy())
    rank = ordinal(feed, item, score)
    ids, q = per_feed_ndcg(feed, base["target"].to_numpy(), rank)
    stored = pl.read_parquet(SID / "per_feed.parquet").sort("feed_id")
    np.testing.assert_array_equal(ids, stored["feed_id"])
    np.testing.assert_array_equal(ids, meta["feed_id"])
    np.testing.assert_allclose(q, stored["deployment_behavioral"], atol=1e-12, rtol=0)
    return rank


def summarize(part, ref, gate):
    baseline, hybrid = (part[k].to_numpy() for k in (ref, gate))
    long = part["size"].to_numpy() >= 120
    delta = hybrid - baseline
    assert np.all(delta[~long] == 0)
    all_feeds = paired_bootstrap(delta, part["user_cluster"].to_numpy())
    long_feeds = paired_bootstrap(delta[long], part["user_cluster"].to_numpy()[long])
    np.testing.assert_allclose(all_feeds["delta_ndcg"], long.mean() * long_feeds["delta_ndcg"], atol=1e-15)
    return {
        "feeds": len(part), "long_feeds": int(long.sum()), "baseline": float(baseline.mean()),
        "hybrid": float(hybrid.mean()), "full_delta": all_feeds, "long_delta": long_feeds,
    }


def apply_reference(frame, ref, hybrid):
    return frame.with_columns(pl.when(pl.col("size") >= 120).then("selected").otherwise(ref).alias(hybrid))


def waves(per, ref, hybrid):
    return {wave: summarize(per.filter(pl.col("tuning") == flag), ref, hybrid)
            for wave, flag in (("early", True), ("late", False))}


def verify_temporal(replica, base, meta, source, sid, selected, hashes):
    manifest_path = HERE / "temporal_training.json"
    manifest = json.loads(manifest_path.read_text())
    hashes["temporal_fit_receipt"] = digest(manifest_path)
    assert digest(replica) == manifest["per_feed_sha256"]
    assert (manifest["fit_feeds"], manifest["held_feeds"], manifest["validation_labels_used_for_updates"]) == (7533, 6880, 0)
    assert manifest["latest_fit_timestamp"] < manifest["first_held_timestamp"] == meta["timestamp"].min()
    scratch = Path("/mnt/c/Users/doly2/AppData/Local/Temp/avito-position-refit-20261120/temporal-7533")
    ranks = []
    for seed in parent.SEEDS:
        record = manifest["runs"][str(seed)]
        assert (record["actual_steps"], record["unique_fit_feeds"], record["observed_feeds"]) == (472, 7533, 15104)
        rank_path = scratch / f"rank-{seed}.npz"
        assert digest(rank_path) == record["rank_sha256"]
        with np.load(rank_path, allow_pickle=False) as archive:
            ranks.append(archive["rank"])
    feed, item = (base[c].to_numpy() for c in parent.KEYS)
    rank = ordinal(feed, item, np.mean(ranks, axis=0))
    ids, values = per_feed_ndcg(feed, base["target"].to_numpy(), rank)
    ordered = source.sort("feed_id")
    np.testing.assert_array_equal(ids, ordered["feed_id"])
    np.testing.assert_allclose(values, ordered["temporal_refit"], atol=1e-12, rtol=0)
    sizes = meta["size"].to_numpy()
    incumbent = np.where(np.repeat((sizes >= 51) & (sizes <= 119), sizes), sid, rank)
    gate = np.where(np.repeat(sizes >= 120, sizes), selected, incumbent)
    scorer = parent.official_scorer()
    verified = {}
    for flag, wave in ((True, "early"), (False, "late")):
        mask = base["tuning"].to_numpy() == flag
        labeled = base.filter(mask).select("feed_id", "target")
        verified[wave] = {name: scorer(labeled.with_columns(pl.Series("score", score[mask])))["ndcg"]
                          for name, score in (("baseline", incumbent), ("hybrid", gate))}
    return verified


def main():
    base, meta, seeds, hashes = parent.load_archive()
    baseline_scores, _, _ = parent.load_ranks(HERE.parent / "outputs", base, meta, seeds, hashes)
    sid = load_sid(base, meta, seeds, hashes)
    feed = base["feed_id"].to_numpy()
    labels = base["target"].to_numpy()
    sizes = meta["size"].to_numpy()
    sid_range = (51 <= sizes) & (sizes <= 119)
    predecessor = np.where(np.repeat(sid_range, sizes), sid, baseline_scores["r02"])
    gate = np.where(np.repeat(sizes >= 120, sizes), baseline_scores["selected"], predecessor)
    per = meta
    for name, scores in (("r02", baseline_scores["r02"]), ("sid_branch", sid), ("selected", baseline_scores["selected"]),
                         ("predecessor", predecessor), ("predecessor_gate", gate)):
        ids, q = per_feed_ndcg(feed, labels, scores)
        np.testing.assert_array_equal(ids, meta["feed_id"])
        per = per.with_columns(pl.Series(name, q))
    report = {"published_full_refit_validation_overlap": {}, "predecessor": waves(per, "predecessor", "predecessor_gate")}
    scorer = parent.official_scorer()
    for flag, wave in ((True, "early"), (False, "late")):
        mask = base["tuning"].to_numpy() == flag
        labeled = base.filter(mask).select("feed_id", "target")
        for name, score in (("baseline", predecessor), ("hybrid", gate)):
            official = scorer(labeled.with_columns(pl.Series("score", score[mask])))
            np.testing.assert_allclose(report["predecessor"][wave][name], official["ndcg"], atol=1e-12, rtol=0)
        local = per.filter(pl.col("tuning") == flag)
        report["predecessor"][wave]["hybrid_minus_r02"] = (local["predecessor_gate"] - local["r02"]).mean()
    for seed in parent.SEEDS:
        fit_path = FULL_RUNS / f"seed-{seed}/fit-occurrences.parquet"
        fit_ids = pl.read_parquet(fit_path)["feed_id"].unique()
        assert len(fit_ids) == 14423 and set(meta["feed_id"]).issubset(fit_ids)
        report["published_full_refit_validation_overlap"][str(seed)] = {
            "unique_fit_feeds": len(fit_ids), "held_feeds_used_in_fit": len(meta), "sha256": digest(fit_path)}
    suffix = per.filter(pl.col("timestamp") > SUFFIX_CUTOFF)
    assert len(suffix) == 2396 and not suffix["tuning"].any()
    ids = set(suffix["feed_id"])
    suffix_rows = base.filter(pl.col("feed_id").is_in(suffix["feed_id"].implode()))
    sf, si, sy = (suffix_rows[c].to_numpy() for c in ("feed_id", "item_id", "target"))
    expanded_ranks = []
    for seed in (42, 666):
        run = EXPANDED / f"seed-{seed}"
        receipt = json.loads((run / "run.json").read_text())
        visits, predictions = run / "fit-occurrences.parquet", run / "validation_predictions.parquet"
        assert digest(visits) == receipt["fit_occurrences_sha256"]
        hashes[f"expanded_12027_seed_{seed}"] = digest(predictions)
        assert hashes[f"expanded_12027_seed_{seed}"] == receipt["validation_sha256"]
        used = pl.read_parquet(visits)
        assert used["feed_id"].n_unique() == 12027 and not ids.intersection(used["feed_id"])
        assert used["timestamp"].max() <= SUFFIX_CUTOFF
        expanded_ranks.append(ordinal(sf, si, checked_scores(predictions, suffix_rows, labels=True)["score"].to_numpy()))
    rank = ordinal(sf, si, np.sum(expanded_ranks, axis=0))
    expanded_feed, expanded_q = per_feed_ndcg(sf, sy, rank)
    np.testing.assert_array_equal(expanded_feed, suffix["feed_id"])
    archived = pl.read_parquet(EXPANDED_REPLAY)
    suffix = suffix.join(archived.select("feed_id", "sid_incumbent", "preserve_sid_expanded"),
                         on="feed_id", how="left", validate="1:1")
    assert not suffix["preserve_sid_expanded"].has_nulls()
    np.testing.assert_allclose(suffix["sid_incumbent"], suffix["predecessor"], atol=1e-12, rtol=0)
    combined_q = np.where(suffix["size"].is_between(51, 119), suffix["sid_branch"], expanded_q)
    np.testing.assert_allclose(suffix["preserve_sid_expanded"], combined_q, atol=1e-12, rtol=0)
    suffix = suffix.with_columns(pl.Series("preserve_sid_expanded", combined_q))
    suffix = apply_reference(suffix, "preserve_sid_expanded", "expanded_gate")
    report["expanded_12027_suffix"] = summarize(suffix, "preserve_sid_expanded", "expanded_gate")
    per = per.join(suffix.select("feed_id", "preserve_sid_expanded", "expanded_gate"), on="feed_id",
                   how="left", validate="1:1")
    hashes["expanded_suffix_per_feed"] = digest(EXPANDED_REPLAY)
    replica = HERE / "temporal_refit.parquet"
    if replica.exists():
        source = pl.read_parquet(replica).select("feed_id", "temporal_refit")
        per = per.join(source, on="feed_id", how="left", validate="1:1")
        if len(source) != len(meta) or per["temporal_refit"].has_nulls() or not per["temporal_refit"].is_finite().all():
            raise ValueError("Prefix-trained refit must cover all evaluation feeds")
        per = per.with_columns(pl.when(pl.col("size").is_between(51,119)).then("sid_branch").otherwise("temporal_refit")
                               .alias("temporal_incumbent"))
        per = apply_reference(per, "temporal_incumbent", "temporal_gate")
        report["temporal_refit"] = waves(per, "temporal_incumbent", "temporal_gate")
        checked = verify_temporal(replica, base, meta, source, sid, baseline_scores["selected"], hashes)
        for wave, values in checked.items():
            for metric, value in values.items():
                np.testing.assert_allclose(report["temporal_refit"][wave][metric], value, atol=1e-12, rtol=0)
        hashes["temporal_refit_per_feed"] = digest(replica)
    out = HERE / "per_feed.parquet"
    per.sort("feed_id").write_parquet(out, compression="zstd")
    report["hashes"] = {**hashes, "per_feed": digest(out)}
    report["depth"] = "Whole-slate binary NDCG, unweighted across complete feeds; gate is inclusive at 120."
    report["references"] = {
        "predecessor": "Previous public submission 0.3712389451: archived 3-seed r02 outside 51..119 and behavioral SID blend within.",
        "expanded_12027_suffix": "Two-seed FP32 472-step refit trained on earlier 12027 feeds; only last 2396 feeds are available and disjoint.",
        "actual_full_refit": "All 14423 validation feeds used to fit each production refit seed. Direct out-of-fit delta on these waves is unavailable.",
    }
    if replica.exists():
        report["references"]["temporal_refit"] = "Three-seed checkpoint-recipe replica restricted to the earlier randomized training prefix plus the archived SID blend on lengths 51..119."
    (HERE / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for key in ("predecessor", "expanded_12027_suffix", "temporal_refit"):
        if key in report:
            print(key, report[key])


if __name__ == "__main__":
    main()

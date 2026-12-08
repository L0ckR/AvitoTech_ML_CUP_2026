"""Compare reduced FDX runs and create template-checked submission files."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from avito_ranker.ensemble.feeds import FeedIndex
from avito_ranker.ensemble.zscore import feed_zscore

from evaluate import write_submission
from neural_prepare import write_json
from .. import validation
from ..aligned_history.compare import bootstrap
from ..fdx16p20.configure import CACHE
from ..swing.measure import ndcg


FLAT = CACHE / "reference-inputs" / "flat"
PARENTS = CACHE / "fdx-parent-scores"
TEMPLATE = CACHE / "raw" / "competition" / "sample_submission.parquet"
ALIGNMENT = Path(__file__).resolve().parents[1] / "promotion" / "fdx-parent-alignment.json"
PILOT_WEIGHTS = (0.0625, 0.125, 0.25, 0.5)
ANCHOR = "lambdamart"
PUBLIC_BEST = "publicbest50_neural50"
TRAIN_ONLY_PAIRS = {
    "hardlabel-pair": ("baseline", "teacher"),
    "fdx-pair": ("fdx", "hybrid"),
}


def sha256(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_split(flat, split, receipt):
    root = flat / split
    table = pl.read_parquet(root / "feeds.parquet")
    sizes = table["M"].to_numpy()
    candidate_feed = np.load(root / "cand_fidx.npy", mmap_mode="r", allow_pickle=False)
    item_ids = np.load(root / "cand_item_id.npy", mmap_mode="r", allow_pickle=False)
    if (table.height != receipt["feeds"] or len(item_ids) != receipt["rows"]
            or not np.array_equal(candidate_feed, np.repeat(np.arange(len(sizes)), sizes))
            or not np.array_equal(table["fidx"].to_numpy(), np.arange(len(sizes)))
            or not np.array_equal(table["cand_off"].to_numpy(), np.cumsum(sizes) - sizes)):
        raise ValueError(f"Incomplete flat {split} feeds or unexpected row order")
    keys = np.column_stack((np.repeat(table["feed_id"].to_numpy(), sizes), item_ids)).astype("<i4", copy=False)
    if hashlib.sha256(keys).hexdigest() != receipt["candidate_keys_sha256"]:
        raise ValueError(f"Candidate keys differ from the parent alignment on {split}")
    return table, candidate_feed, keys


def load_scores(folder, name, split, rows, expected_sha=None):
    file = folder / f"{name}-{split}.npy"
    signature = sha256(file)
    if expected_sha and signature != expected_sha:
        raise ValueError(f"Unexpected parent artifact for {name} on {split}")
    scores = np.load(file, allow_pickle=False).astype(np.float32, copy=False)
    if scores.shape != (rows,) or not np.isfinite(scores).all():
        raise ValueError(f"Expected complete finite scores at {file}")
    return scores, signature


def midrank(scores, row_feeds):
    rows = pl.DataFrame({"feed": row_feeds, "score": scores})
    return rows.select(pl.col("score").rank("average").over("feed").cast(pl.Float32)).to_series().to_numpy()


def tie_free_ranks(scores, anchor, feed_index, row_feeds, item_ids):
    """Preserve the mixed ordering and resolve ties by anchor score, then item ID."""
    order = np.lexsort((item_ids, -anchor, -scores, row_feeds))
    ranks = np.empty(len(scores), dtype=np.float32)
    ranks[order] = feed_index.sizes[row_feeds] - 1 - feed_index.row_in_feed
    return ranks


def half_z_mix(scores, sources, feed_index, row_feeds, item_ids):
    base, other = (scores[name] for name in sources)
    mixed = 0.5 * (feed_zscore(feed_index, base) + feed_zscore(feed_index, other))
    return tie_free_ranks(mixed, base, feed_index, row_feeds, item_ids)


def student_ensemble(scores, branches, feed_index, row_feeds, item_ids):
    """Use FDX's equal weights over students within each branch, then over branches."""
    pooled = []
    for students in branches:
        mean = np.mean([feed_zscore(feed_index, scores[name]) for name in students], axis=0)
        pooled.append(feed_zscore(feed_index, mean))
    return tie_free_ranks(np.mean(pooled, axis=0), scores[branches[0][0]], feed_index, row_feeds, item_ids)


def rank_mix(weight, anchor, anchor_rank, pilot_rank, feed_index, row_feeds, item_ids):
    if weight == 0:
        return anchor
    # Dividing by feed size would leave the order unchanged and round exact ties unevenly.
    mixed = (1 - weight) * anchor_rank + weight * pilot_rank
    return tie_free_ranks(mixed, anchor, feed_index, row_feeds, item_ids)


def wave_masks(table):
    timestamps = table["timestamp"].to_numpy()
    users = table["user_id"].to_numpy()
    future = timestamps > validation.FIT_END
    groups = {"all": np.ones(len(users), dtype=bool),
              "calibration": ~future & ~np.isin(users, np.unique(users[future & (users > 0)])),
              "early": future & (timestamps <= validation.TUNE_END),
              "late": timestamps > validation.TUNE_END,
              "held": future}
    if int(groups["calibration"].sum()) != 7533:
        raise ValueError("Unexpected calibration roster")
    for wave in ("all", "early", "late"):
        mask = groups[wave]
        if (int(mask.sum()), int(table["M"].to_numpy()[mask].sum())) != validation.EXPECTED[wave]:
            raise ValueError(f"Unexpected roster for {wave}")
    return groups


def pair(values, reference, users, feeds):
    delta = values - reference
    return {"delta_ndcg": float(delta.mean()), "cluster_bootstrap_ci95": bootstrap(delta, users, feeds, 224061),
            "better_feeds": int((delta > 1e-12).sum()), "worse_feeds": int((delta < -1e-12).sum())}


def test_changes(scores, reference, row_feeds, sizes, item_ids):
    starts = np.cumsum(sizes) - sizes
    best = np.lexsort((item_ids, -scores, row_feeds))
    base = np.lexsort((item_ids, -reference, row_feeds))
    positions = np.arange(len(scores)) - np.repeat(starts, sizes)
    in_best = np.zeros(len(scores), dtype=bool)
    in_base = in_best.copy()
    in_best[best[positions < 10]] = True
    in_base[base[positions < 10]] = True
    return {"top1_changed": int((best[starts] != base[starts]).sum()),
            "top10_set_changed": int(np.unique(row_feeds[in_best != in_base]).size)}


def serialize_submission(file, scores, keys, template):
    predictions = pl.DataFrame({"feed_id": keys[:, 0], "item_id": keys[:, 1], "score": scores})
    with TemporaryDirectory(dir=file.parent) as tmp:
        pending = Path(tmp) / file.name
        write_submission(predictions, template, pending)
        checked = pl.read_parquet(pending)
        expected = pl.read_parquet(template, columns=validation.KEYS)
        if (checked.schema != {"feed_id": pl.Int32, "item_id": pl.Int32, "score": pl.Float32}
                or not checked.select(validation.KEYS).equals(expected)
                or not checked["score"].is_finite().all()):
            raise ValueError("Written submission differs from the template or has invalid scores")
        pending.replace(file)
    return {"file": str(file), "rows": len(scores), "sha256": sha256(file)}


def run(args):
    names, held_names = args.model, args.held_model
    all_names = [*names, *held_names]
    if (len(set(all_names)) != len(all_names)
            or any(not re.fullmatch(r"[a-z][a-z0-9_-]*", name) for name in all_names)
            or set(all_names) & {ANCHOR, "neural", PUBLIC_BEST, "selected", "pilot", "blend-publicbest",
                                "standalone_pilot", "exploratory_public_best_blend"}):
        raise ValueError("Pilot models require distinct lowercase names that differ from the parent names")
    temporal_mixes = {}
    for name in held_names:
        if name.endswith("-temporal") and (base := name.removesuffix("-temporal")) in names:
            temporal_mixes[f"{name}-mix"] = (base, name)
    if set(temporal_mixes) & set(all_names):
        raise ValueError("The fixed temporal blends require distinct output names")
    held_only = [*held_names, *temporal_mixes]
    branches = (("fdx", "hybrid"), ("fdx-trajectory-temporal", "hybrid-temporal"))
    make_ensemble = set(branches[0]).issubset(names) and set(branches[1]).issubset(held_names)
    if make_ensemble:
        temporal_mixes["fdx-adapted-pair"] = branches[1]
        held_only.extend(["fdx-adapted-pair", "fdx-final"])
    alignment = json.loads(ALIGNMENT.read_text())
    table, row_feeds, val_keys = load_split(args.flat, "val", alignment["val"])
    val_index = FeedIndex.from_table(table)
    val_sizes = val_index.sizes
    groups = wave_masks(table)
    labels = np.load(args.flat / "val" / "cand_target.npy", allow_pickle=False)
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Validation requires binary labels")

    val_scores, test_scores, signatures = {}, {}, {}
    for split, scores in (("val", val_scores), ("test", test_scores)):
        entry = alignment[split]
        for name in [*entry["models"], *all_names]:
            parent = entry["models"].get(name)
            scores[name], signature = load_scores(args.parents if parent else args.output, name, split,
                                                  entry["rows"], parent["aligned_sha256"] if parent else None)
            signatures.setdefault(name, {})[split] = signature

    train_only_pairs = {
        name: sources for name, sources in TRAIN_ONLY_PAIRS.items() if set(sources).issubset(names)
    }
    test_table, test_rows, test_keys = load_split(args.flat, "test", alignment["test"])
    test_index = FeedIndex.from_table(test_table)
    test_sizes = test_index.sizes
    for name, sources in train_only_pairs.items():
        if name in all_names:
            raise ValueError(f"{name} is reserved for the fixed two-member ensemble")
        val_scores[name] = half_z_mix(val_scores, sources, val_index, row_feeds, val_keys[:, 1])
        test_scores[name] = half_z_mix(test_scores, sources, test_index, test_rows, test_keys[:, 1])
    names = [*names, *train_only_pairs]

    anchor = val_scores[ANCHOR]
    anchor_rank = midrank(anchor, row_feeds)
    metrics = {name: ndcg(row_feeds, labels, score) for name, score in val_scores.items()}
    for name, sources in temporal_mixes.items():
        scores = half_z_mix(val_scores, sources, val_index, row_feeds, val_keys[:, 1])
        metrics[name] = ndcg(row_feeds, labels, scores)
    if make_ensemble:
        scores = student_ensemble(val_scores, branches, val_index, row_feeds, val_keys[:, 1])
        metrics["fdx-final"] = ndcg(row_feeds, labels, scores)
        test_scores["fdx-final"] = student_ensemble(test_scores, branches, test_index, test_rows, test_keys[:, 1])
    for parent in alignment["val"]["models"]:
        for wave, known in alignment["val"]["models"][parent]["ndcg"].items():
            np.testing.assert_allclose(metrics[parent][groups[wave]].mean(), known, atol=1e-12, rtol=0)
    calibration = groups["calibration"]
    selected, selected_weight = None, 0.0
    best_calibration = float(metrics[ANCHOR][calibration].mean())
    grid = {ANCHOR: best_calibration}
    for name in names:
        rank = midrank(val_scores[name], row_feeds)
        for weight in PILOT_WEIGHTS:
            key = f"{ANCHOR}+{name}@{weight:g}"
            scores = rank_mix(weight, anchor, anchor_rank, rank, val_index, row_feeds, val_keys[:, 1])
            values = ndcg(row_feeds, labels, scores)
            grid[key] = float(values[calibration].mean())
            if grid[key] > best_calibration + 1e-12:
                best_calibration, selected, selected_weight = grid[key], name, weight
                metrics["selected"] = values
    metrics.setdefault("selected", metrics[ANCHOR])
    best_pilot = max(names, key=lambda name: metrics[name][calibration].mean())

    contrasts = [(name, ANCHOR) for name in [*names, "selected"]]
    contrasts.append(("selected", "neural"))
    contrasts.extend((name, names[0]) for name in names[1:])
    contrasts.extend((name, reference) for name, reference in
                     (("fdx_kd", "fdx"), ("hybrid", "fdx"), ("hybrid", "fdx_kd"),
                      ("fdx-pair", "hardlabel-pair"))
                     if name in names and reference in names)
    contrasts.extend((name, reference) for name in held_names for reference in [ANCHOR, *names])
    contrasts.extend((name, reference) for name, sources in temporal_mixes.items() for reference in [ANCHOR, *sources])
    if make_ensemble:
        for model in ("fdx-final", "fdx-adapted-pair"):
            contrasts.extend((model, ref) for ref in [ANCHOR, *names, *held_names])
        contrasts.append(("fdx-adapted-pair", "fdx-final"))
    contrasts = list(dict.fromkeys(contrasts))
    waves = {}
    for wave, mask in groups.items():
        is_held = wave in ("early", "late", "held")
        values = {name: float(per_feed[mask].mean()) for name, per_feed in metrics.items()
                  if is_held or name not in held_only}
        waves[wave] = {"feeds": int(mask.sum()), "rows": int(val_sizes[mask].sum()), "ndcg": values}
        if is_held:
            users, feeds = (table[key].to_numpy()[mask] for key in ("user_id", "feed_id"))
            waves[wave]["paired"] = {f"{name}_minus_{reference}": pair(metrics[name][mask], metrics[reference][mask], users, feeds)
                                      for name, reference in contrasts}

    for name, sources in temporal_mixes.items():
        test_scores[name] = half_z_mix(test_scores, sources, test_index, test_rows, test_keys[:, 1])
    output = args.output
    files = {"standalone_pilot": serialize_submission(output / "submission-pilot.parquet", test_scores[best_pilot],
                                                      test_keys, args.template)}
    for name in held_only:
        files[name] = serialize_submission(output / f"submission-{name}.parquet", test_scores[name],
                                           test_keys, args.template)
    selected_scores = test_scores[ANCHOR]
    changes = {"standalone_vs_lambdamart": test_changes(test_scores[best_pilot], test_scores[ANCHOR], test_rows,
                                                         test_sizes, test_keys[:, 1])}
    if selected is not None:
        rank = midrank(test_scores[selected], test_rows)
        anchor_rank = midrank(test_scores[ANCHOR], test_rows)
        selected_scores = rank_mix(selected_weight, test_scores[ANCHOR], anchor_rank, rank,
                                   test_index, test_rows, test_keys[:, 1])
        public_rank = midrank(test_scores[PUBLIC_BEST], test_rows)
        public_scores = rank_mix(selected_weight, test_scores[PUBLIC_BEST], public_rank, rank,
                                 test_index, test_rows, test_keys[:, 1])
        files["exploratory_public_best_blend"] = serialize_submission(output / "submission-blend-publicbest.parquet",
                                                                        public_scores, test_keys, args.template)
        changes["exploratory_vs_public_best"] = test_changes(public_scores, test_scores[PUBLIC_BEST], test_rows,
                                                              test_sizes, test_keys[:, 1])
    changes["selected_vs_lambdamart"] = test_changes(selected_scores, test_scores[ANCHOR], test_rows,
                                                     test_sizes, test_keys[:, 1])
    files["selected"] = serialize_submission(output / "submission.parquet", selected_scores, test_keys, args.template)

    result = {"calibration_fit_end": validation.FIT_END, "early_wave_end": validation.TUNE_END,
              "calibration_users_excluded_if_present_in_held_waves": True,
              "held_waves_previously_used_in_project": True,
              "parent_validation_scores_are_cached_oof": True,
              "rank_grid": grid, "selected": {"anchor": ANCHOR, "pilot": selected, "pilot_weight": selected_weight},
              "fixed_blend_normalization": "native FDX within-feed z-score",
              "parent_blend_normalization": "within-feed midranks",
              "blend_tie_break": "higher anchor score followed by lower item_id; zero weight keeps raw anchor",
              "held_only_models": held_only,
              "fixed_train_only_blends": train_only_pairs,
              "final_student_branches": branches if make_ensemble else None,
              "fixed_temporal_blends": {name: {"base": base, "adapted": adapted, "adapted_weight": 0.5}
                                        for name, (base, adapted) in temporal_mixes.items()},
              "best_standalone_pilot": best_pilot, "waves": waves, "submissions": files,
              "test_changes": changes,
              "test_only_public_parent": {"name": PUBLIC_BEST, "previous_public_ndcg": alignment["test"]["models"][PUBLIC_BEST]["public_ndcg"]},
              "candidate_keys_sha256": {split: entry["candidate_keys_sha256"] for split, entry in alignment.items()},
              "prediction_sha256": signatures}
    write_json(output / "blend-report.json", result)
    print(json.dumps({"standalone_pilot": best_pilot, "selected": result["selected"],
                      "ndcg": {wave: row["ndcg"] for wave, row in waves.items()}}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", action="append", required=True, help="Model prefix in the output directory, control first")
    parser.add_argument("--held-model", action="append", default=[],
                        help="Model prefix excluded from calibration, all-val metrics, and blend selection")
    parser.add_argument("--flat", type=Path, default=FLAT)
    parser.add_argument("--parents", type=Path, default=PARENTS)
    parser.add_argument("--template", type=Path, default=TEMPLATE)
    run(parser.parse_args())

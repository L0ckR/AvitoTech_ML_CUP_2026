"""Assess broad and conditional interaction rankers under fixed category slots."""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
if (HERE / "pilot_assess.py").is_file():
    from pilot_assess import check_original_ensemble, metrics_for, raw_validation, record
else:
    sys.path.insert(0, str(HERE.parents[1] / "leader_pilots_20261118"))
    from assess import check_original_ensemble, metrics_for, raw_validation, record
from compare import KEYS, SEEDS, checked_scores, digest, ordinal, per_feed_ndcg
from evaluate import write_submission
from neural_prepare import write_json
from neural_train import FIT_END
from objective import fixed_category_slots

ARMS = ("broad", "conditional")


def read_categories(path, keys, validation):
    scan = pl.scan_parquet(sorted(path.glob("*.parquet")))
    if validation:
        scan = scan.filter(pl.col("timestamp") > FIT_END)
    categories = (
        scan.select("feed_id", "item_id", "category_id").explode("item_id", "category_id")
        .with_columns(pl.col(KEYS).cast(pl.Int64)).sort(KEYS).collect()
    )
    if not categories.select(KEYS).equals(keys.select(KEYS)) or categories["category_id"].null_count():
        raise ValueError("Official category inputs differ from candidate keys")
    return categories["category_id"].to_numpy()


class Reference:
    def __init__(self, original, raw, expected, validation):
        file = "validation_predictions.parquet" if validation else "submission.parquet"
        reference = "ensemble-validation.parquet" if validation else "submission-ensemble.parquet"
        self.keys = expected
        self.feed, self.item = (expected[name].to_numpy() for name in KEYS)
        self.category = read_categories(raw, expected, validation)
        archived = [checked_scores(original / f"seed-{seed}" / file, expected, labels=validation) for seed in SEEDS]
        existing = checked_scores(original / reference, expected, labels=validation)
        self.base = check_original_ensemble(archived, existing)
        self.summed = sum(ordinal(self.feed, self.item, frame["score"].to_numpy()) for frame in archived)

    def single_and_pooled(self, score, mask=None):
        values = tuple(self.__dict__[name] for name in ("feed", "item", "category", "base", "summed"))
        feed, item, category, base, summed = (value[mask] for value in values) if mask is not None else values
        single = ordinal(feed, item, score)
        pooled = ordinal(feed, item, summed + single)
        slots = fixed_category_slots(feed, item, category, base, pooled)
        original_category_order = category[np.lexsort((item, -base, feed))]
        new_category_order = category[np.lexsort((item, -slots, feed))]
        if not np.array_equal(original_category_order, new_category_order):
            raise ValueError("Slot-aware export would change the category sequence")
        return single, pooled, slots


def tuning_score(reference, scored):
    mask = reference.keys["tuning"].to_numpy()
    expected = reference.keys.filter(pl.col("tuning")).select(*KEYS, "target")
    sorted_scored = scored.with_columns(pl.col(KEYS).cast(pl.Int64)).sort(KEYS)
    if not sorted_scored.select(*KEYS, "target").equals(expected):
        raise ValueError("Tuning predictions differ from official keys or labels")
    _, _, slots = reference.single_and_pooled(sorted_scored["score"].to_numpy(), mask)
    return float(per_feed_ndcg(reference.feed[mask], expected["target"].to_numpy(), slots)[1].mean())


def assess(original, runs, output, prepared, sid_policy, sid_submission):
    raw_val = prepared / "val/impressions"
    expected, per = raw_validation(raw_val)
    ref = Reference(original, raw_val, expected, validation=True)
    per = per.with_columns(pl.Series("r02", metrics_for(per, expected, ref.base)))
    sid = pl.read_parquet(sid_policy).with_columns(pl.col("feed_id").cast(pl.Int64)).sort("feed_id")
    if not sid["feed_id"].equals(per["feed_id"]):
        raise ValueError("Cached SID policy coverage differs from official feeds")
    np.testing.assert_allclose(sid["r02"], per["r02"], rtol=0, atol=1e-12)
    counts = expected.group_by("feed_id").len().sort("feed_id")["len"].to_numpy()
    active = (counts >= 51) & (counts <= 119)
    conditional_sid = np.where(active, sid["deployment_behavioral"], per["r02"])
    per = per.with_columns(pl.Series("sid_51_119", conditional_sid))

    metadata = {}
    for arm in ARMS:
        folder = runs / arm
        run = json.loads((folder / "run.json").read_text())
        if run["state"] != "completed" or run["arm"] != arm:
            raise ValueError("Missing completed interaction checkpoint")
        path = folder / "validation_predictions.parquet"
        prediction = checked_scores(path, expected, labels=True)
        ranks = ref.single_and_pooled(prediction["score"].to_numpy())
        per = per.with_columns(
            *(pl.Series(f"{name}_{arm}", metrics_for(per, expected, rank))
              for name, rank in zip(("single", "full", "slot"), ranks))
        )
        per = per.with_columns(pl.Series(f"keep_sid_{arm}", np.where(active, conditional_sid, per[f"slot_{arm}"])))
        metadata[arm] = {
            "epoch": run["selected_epoch"], "model_sha256": digest(folder / "model.pt"),
            "validation_sha256": digest(path), "test_sha256": digest(folder / "submission.parquet"),
        }
    contrasts = {
        "slot_conditional_vs_broad": ("slot_broad", "slot_conditional"),
        "slot_conditional_vs_r02": ("r02", "slot_conditional"),
        "slot_conditional_vs_sid_51_119": ("sid_51_119", "slot_conditional"),
        "slot_broad_vs_r02": ("r02", "slot_broad"),
        "keep_sid_conditional_vs_broad": ("keep_sid_broad", "keep_sid_conditional"),
        "keep_sid_conditional_vs_sid_51_119": ("sid_51_119", "keep_sid_conditional"),
        "full_conditional_vs_broad": ("full_broad", "full_conditional"),
        "full_conditional_vs_r02": ("r02", "full_conditional"),
        "full_conditional_vs_sid_51_119": ("sid_51_119", "full_conditional"),
        "single_conditional_vs_broad": ("single_broad", "single_conditional"),
    }
    estimates = {}
    for split, flag in (("tuning", True), ("late", False)):
        part = per.filter(pl.col("tuning") == flag)
        estimates[split] = {name: record(part, base, candidate) for name, (base, candidate) in contrasts.items()}

    template = prepared / "sample_submission.parquet"
    official = pl.read_parquet(template, columns=KEYS).with_columns(pl.col(KEYS).cast(pl.Int64)).sort(KEYS)
    if len(official) != 2_904_806 or official["feed_id"].n_unique() != 28_595:
        raise ValueError("Wrong official test coverage")
    test = Reference(original, prepared / "test/impressions", official, validation=False)
    old_sid = checked_scores(sid_submission, official)["score"].to_numpy()
    _, lengths = np.unique(test.feed, return_counts=True)
    preserve = np.repeat((lengths >= 51) & (lengths <= 119), lengths)
    if ((lengths >= 51) & (lengths <= 119)).sum() != 7704:
        raise ValueError("Wrong test coverage for the published SID policy")
    output.mkdir(parents=True, exist_ok=True)
    per.write_parquet(output / "per_feed.parquet", compression="zstd")
    test_paths = {}
    for arm in ARMS:
        logits = checked_scores(runs / arm / "submission.parquet", official)["score"].to_numpy()
        _, _, ranks = test.single_and_pooled(logits)
        for policy, chosen in (("slot", ranks), ("keep-sid", np.where(preserve, old_sid, ranks))):
            filename = f"submission-event-interaction-{policy}-{arm}.parquet"
            write_submission(official.with_columns(pl.Series("score", chosen)), template, output / filename)
            test_paths[f"{policy}_{arm}"] = {"file": filename, "sha256": digest(output / filename)}
    result = {"state": "completed", "evaluation": estimates, "arms": metadata, "test": test_paths}
    write_json(output / "report.json", result)
    print(json.dumps({"comparison_late": estimates["late"], "test": test_paths}), flush=True)

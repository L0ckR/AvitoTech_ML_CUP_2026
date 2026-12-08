"""Assess fixed epochs without checkpoint or blend-weight selection."""

import json

import numpy as np
import polars as pl

from assess_interaction import Reference, metrics_for, raw_validation
from compare import checked_scores, digest, paired_bootstrap
from neural_prepare import write_json
from train_stability import EPOCHS, MODES, PARENTS


def statistics(part, base, candidate, interval=True):
    a, b = (part[name].to_numpy() for name in (base, candidate))
    result = {"base_ndcg": float(a.mean()), "candidate_ndcg": float(b.mean()),
              "delta_ndcg": float((b - a).mean())}
    if interval:
        result.update(paired_bootstrap(b - a, part["user_cluster"].to_numpy()))
    return result


def assess(original, prepared, runs, output):
    raw = prepared / "val/impressions"
    expected, per = raw_validation(raw)
    reference = Reference(original, raw, expected, validation=True)
    per = per.with_columns(pl.Series("r02", metrics_for(per, expected, reference.base)))
    test_files = {}
    epoch_zero_delta = {}
    names = ("single", "full_blend25", "slot_blend25")
    for parent in PARENTS:
        state_zero = None
        for mode in MODES:
            folder = runs / f"{parent}-{mode}"
            run = json.loads((folder / "run.json").read_text())
            if run["state"] != "completed" or run["parent"] != parent or run["mode"] != mode:
                raise ValueError(f"Invalid run record for {folder.name}")
            for epoch in range(EPOCHS + 1):
                path = folder / f"validation-epoch-{epoch}.parquet"
                if digest(path) != run["score_files"][path.name]:
                    raise ValueError("Raw validation prediction file differs from worker record")
                score = checked_scores(path, expected, labels=True)["score"].to_numpy()
                if epoch == 0:
                    if state_zero is None:
                        state_zero = score
                    else:
                        np.testing.assert_allclose(state_zero, score, rtol=0, atol=1e-5)
                        epoch_zero_delta[parent] = float(np.max(np.abs(state_zero - score)))
                    # Both arms start from identical checked weights. Use a
                    # common starting rank if cross-device rounding differs.
                    score = state_zero
                values = reference.single_and_pooled(score)
                per = per.with_columns(*[
                    pl.Series(f"{parent}_{mode}_{epoch}_{name}", metrics_for(per, expected, rank))
                    for name, rank in zip(names, values)
                ])
            test_path = folder / "test-epoch-2.parquet"
            if digest(test_path) != run["score_files"][test_path.name]:
                raise ValueError("Fixed final raw test predictions differ from worker record")
            test_files[f"{parent}-{mode}"] = {"file": str(test_path.relative_to(output.parent)),
                                             "sha256": run["score_files"][test_path.name]}
    evaluation = {}
    for split, flag in (("tuning", True), ("late", False)):
        part = per.filter(pl.col("tuning") == flag)
        primary = {}
        by_epoch = []
        for epoch in range(EPOCHS + 1):
            for parent in PARENTS:
                for view in names:
                    control, head = (f"{parent}_{mode}_{epoch}_{view}" for mode in MODES)
                    start = f"{parent}_full_0_{view}"
                    interval = epoch == EPOCHS
                    contrast = statistics(part, control, head, interval=interval)
                    if interval and view == "single":
                        primary[parent] = contrast
                    by_epoch.append({
                        "parent": parent, "epoch": epoch, "view": view,
                        "head_vs_full": contrast,
                        "full_vs_r02": statistics(part, "r02", control, interval=interval),
                        "head_vs_r02": statistics(part, "r02", head, interval=interval),
                        "full_vs_epoch0": statistics(part, start, control, interval=interval),
                        "head_vs_epoch0": statistics(part, start, head, interval=interval),
                    })
        evaluation[split] = {"primary_epoch2_standalone": primary, "endpoint_and_trajectory": by_epoch}
    output.mkdir(parents=True, exist_ok=False)
    per.write_parquet(output / "per_feed.parquet", compression="zstd")
    report = {
        "state": "completed", "evaluation": evaluation,
        "epoch_zero_equal_within_pair": all(value == 0.0 for value in epoch_zero_delta.values()),
        "epoch_zero_max_logit_delta": epoch_zero_delta,
        "selection": "fixed epoch 2 with validation snapshots of epoch 0 and 1",
        "raw_test_final_endpoints": test_files,
    }
    write_json(output / "report.json", report)
    print(json.dumps({"state": "completed", "epoch2_late": evaluation["late"]["primary_epoch2_standalone"]}), flush=True)

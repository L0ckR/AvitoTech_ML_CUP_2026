"""Compare the single fixed full-data refit and the five-model bag on unlabelled test menus."""
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from . import external, train
from .. import evaluate as adaptation, features, folds, run
from ..dataset import Split
from ..upstream import load
from ... import evaluate as ev, seed_pool
from ...weight_average import after_fullft as reference, collect


def predict_full(plan):
    ft, _, planner = load()
    test = None
    source_dir = train.WORK / "all"
    test_sha = ev.sha(run.HERE / "inputs-test.json")
    digests = {}
    for seed in collect.SEEDS:
        path = source_dir / f"{seed}-test.parquet"
        card = source_dir / f"{seed}-weights.json"
        note = json.loads(card.read_text())
        ckpt = source_dir / f"adapted-{seed}.pt"
        if (note["seed"] != seed or note["fold"] != -1 or note["mode"] != "all" or note["fit_random_seed"] != 0
                or note["weights_sha"] != ev.sha(ckpt) or note["fit_sha"] != plan["subsets"]["full"]["sha"]
                or note["fit_feeds"] != 14423 or note["steps"] != plan["subsets"]["full"]["four_epoch_steps"]
                or note["protocol_sha"] != ev.sha(external.HERE / "protocol.md")
                or note["feature_sha"] != ev.sha(run.HERE / "inputs-val.json") or note["source_sha"] != ev.sha(collect.frame(seed, 200))):
            raise ValueError("Expected both fixed all-val fits from graph200")
        old = json.loads(path.with_suffix(".json").read_text()) if path.with_suffix(".json").exists() else {}
        if (not path.exists() or old.get("sha") != ev.sha(path) or old.get("weights_sha") != note["weights_sha"]
                or old.get("inputs_sha") != test_sha):
            if test is None:
                test = Split("test", "cpu", planner)
            src, source_sha = run.source(seed, 200)
            saved = torch.load(ckpt, weights_only=True, map_location="cpu")
            mean, std = (np.asarray(saved[c], "f4") for c in ("mean", "std"))
            if (hashlib.sha256(mean.tobytes()+std.tobytes()).hexdigest() != note["scale_sha"]
                    or source_sha != note["source_sha"] or saved["proof"] != {k:note[k] for k in saved["proof"]}):
                raise ValueError("The full fit test weights, source or scaler differ from training")
            test.apply_scaler(mean, std)
            model = ft.build_ranker(src, n_finetune_extras=len(features.NAMES))
            model.use_validation_domain()
            model.load_state_dict(saved["model"], strict=True)
            result = test.predict(model)
            run.save_scores(result, path)
            ev.write_report(path.with_suffix(".json"), dict(sha=ev.sha(path), inputs_sha=test_sha,
                    weights_sha=note["weights_sha"], source_sha=source_sha, weights_card_sha=ev.sha(card), rows=len(result)))
            del model, result
        digests[seed] = ev.sha(path)
    del test
    gc.collect()
    return digests


def compare_ranks(scores, other, keys, off):
    sizes = np.diff(off)
    feeds, items = (keys[c].to_numpy() for c in ev.KEY)
    order, previous = (np.lexsort((items, -s, feeds)) for s in (scores, other))
    same = items[order] == items[previous]
    changed = ~same[off[:-1]]
    return dict(feeds=len(sizes), candidates=len(keys), changed_top1=int(changed.sum()),
                equal_rank_fraction=float(same.mean()), identical_rankings=int(np.logical_and.reduceat(same, off[:-1]).sum()),
                changed_top1_by_length={label:int(changed[sel].sum()) for label,sel in
                    (("1-50",sizes<=50), ("51-119",(sizes>=51)&(sizes<120)), ("120+",sizes>=120))})


def evaluate():
    plan = json.loads((external.HERE / "plan.json").read_text())
    stability = json.loads((external.HERE / "ladder.json").read_text())
    if stability["plan_sha"] != ev.sha(external.HERE / "plan.json"):
        raise ValueError("The independent time-transfer comparison has not finished for this roster")
    if not json.loads((run.HERE / "partial-oof.json").read_text())["complete"]:
        raise ValueError("Strict five-fold validation is pending")
    inputs = predict_full(plan)
    # The production OOF driver may already have exported the ten predictions.
    # Its per-member lock prevents two exporters from evaluating simultaneously.
    for fold in range(5):
        for seed in collect.SEEDS:
            folds.verify_or_run(fold, seed, "test")
    keys, off = seed_pool.canonical("test")
    raw_file = collect.WORK / "200-test-lastpool.parquet"
    provenance = json.loads((run.HERE / "temporal-test-verified.json").read_text())["files_sha256"]
    if (ev.sha(raw_file) != provenance["source_logits"] or
           ev.sha(ev.TEMPLATE) != provenance["template"] or provenance["public_parent"] != ev.PARENT_SHA):
        raise ValueError("Published numerical origins changed")
    raw_frame = pl.read_parquet(raw_file)
    if not raw_frame.select(ev.KEY).cast(keys.schema).equals(keys):
        raise ValueError("Different graph200 test candidates")
    raw = {n:raw_frame[n].to_numpy() for n in ("last42", "last666")}
    directory = train.WORK / "all"
    tuned = {s:ev.keyed_scores(directory / f"{s}-test.parquet", keys) for s in collect.SEEDS}
    full_neural = adaptation.neural_score(raw, tuned, off)
    bagged, paths = adaptation.pooled("test", keys, "oof")
    bag_neural = adaptation.neural_score(raw, bagged, off)
    kernel = json.loads((ev.kernel.HERE / "submission.json").read_text())["file"]
    parent_path = ev.kernel.HERE / kernel
    if ev.sha(parent_path) != ev.PARENT_SHA:
        raise ValueError("Unexpected competition parent")
    parent = ev.keyed_scores(parent_path, keys)
    full = reference.half(parent, full_neural, off)
    bag = reference.half(parent, bag_neural, off)
    time_card = json.loads((run.HERE / "temporal-submission.json").read_text())
    if ev.sha(Path(time_card["path"])) != reference.ISSUED_FT:
        raise ValueError("Wrong temporal comparator")
    temporal = ev.keyed_scores(Path(time_card["path"]), keys)
    payload = train.WORK / "full-test-neural.parquet"
    run.save_scores(keys.with_columns(pl.Series("score", full_neural)), payload)
    output = external.HERE / "submission-graph200-fullfit-14423.parquet"
    receipt = ev.build_test(payload, output, .5)
    np.testing.assert_array_equal(ev.keyed_scores(output, keys).view("u4"), full.view("u4"))
    bag_card = run.HERE / "oof-submission.json"
    bag_sha = None
    if bag_card.exists():
        meta = json.loads(bag_card.read_text())
        bag_path = Path(meta["path"])
        bag_sha = ev.sha(bag_path)
        if bag_sha != meta["sha256"]:
            raise ValueError("Wrong OOF test export")
        np.testing.assert_array_equal(ev.keyed_scores(bag_path, keys).view("u4"), bag.view("u4"))
    report = dict(**receipt, full_test_logits_sha=inputs, bag_test_logits_sha=paths,
                  bag_submission_sha=bag_sha, temporal_submission_sha=reference.ISSUED_FT,
                  vs_bag=compare_ranks(full, bag, keys, off), vs_temporal=compare_ranks(full, temporal, keys, off),
                  longer_past_fit_beats_bag_both_outer=stability["full_beats_bag_both"],
                  test_outcomes_available=False, test_rank_tie_breaker="Ascending item_id", public=None)
    ev.write_report(external.HERE / "test-comparison.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    evaluate()

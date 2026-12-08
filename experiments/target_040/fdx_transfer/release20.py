"""Compare the completed 20% FDX transfer to the 1% pilot and the original ranker."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from neural_prepare import write_json
from .. import validation
from ..aligned_history.compare import bootstrap
from ..fdx16p20.configure import CACHE
from ..fdx16p20.storage import digest
from . import verify


HERE = Path(__file__).resolve().parent
FLAT = CACHE / "reference-inputs" / "flat"
HISTORICAL = CACHE / "tree-mixture-544-graph-student64-target-mix" / "val.parquet"
EXPECTED = {
    32_768: (2_535_675, "736f36bcd793a77a8b5e91bd692b5664ef4a85310be41d2f585ccb837b50fdb4"),
    630_242: (49_102_951, "952f251c78beae7754ecd078b917f77d28d7dd7383ce20d4d8bbd5b97bdccf49"),
}
STUDENT_ARGS = dict(width=128, epochs=3, sample_seed=20261202, seed=951, history=256,
                    max_candidates=8192, max_feeds=128, device="cuda")
ADAPTED = "fdx-trajectory-temporal"
MODELS = ("historical", "fdx_1pct", "fdx_20pct")
COMPARISONS = (("fdx_1pct", "historical"), ("fdx_20pct", "historical"), ("fdx_20pct", "fdx_1pct"))


def read_json(path):
    return json.loads(path.read_text())


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Checksum differs for {path}")
    return path


def trained(student, feeds):
    import torch

    manifest = read_json(student / "settings.json")
    rows, indices = EXPECTED[feeds]
    if (manifest["feeds"] != feeds or manifest["args"]["feeds"] != feeds
            or manifest["candidate_rows"] != rows or manifest["feed_indices_sha256"] != indices
            or {k: manifest["args"][k] for k in STUDENT_ARGS} != STUDENT_ARGS):
        raise ValueError(f"Different student scale or configuration in {student}")
    stats = {}
    for model in ("baseline", "teacher", "fdx"):
        path = student / f"{model}.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        receipt = checkpoint["stats"]
        if (checkpoint["run"] != manifest or receipt["epochs"] != 3 or receipt["steps"] < 1
                or (receipt["pseudo_feeds"] > 0) != (model == "fdx")):
            raise ValueError(f"Incomplete checkpoint or different settings in {path}")
        stats[model] = {**receipt, "checkpoint_sha256": digest(path)}
        expected = {"val": 1_389_971, "test": 2_904_806}
        if model != "fdx":
            expected["train"] = rows
        for split, count in expected.items():
            array = np.load(student / f"{model}-{split}.npy", mmap_mode="r", allow_pickle=False)
            if array.shape != (count,) or array.dtype != np.float32:
                raise ValueError(f"Incomplete {model} {split} forecasts")
    return {"student": str(student.resolve()), "feeds": feeds, "candidates": rows,
            "fraction_train_feeds": feeds / 3_151_208, "feed_indices_sha256": indices,
            "settings_sha256": digest(student / "settings.json"), "stages": stats}


def adapted(student):
    note = read_json(student / f"{ADAPTED}.json")
    checked(student / "fdx.pt", note["checkpoint_sha256"])
    checked(student / "fdx-val.npy", note["base_scores_sha256"])
    for split in ("val", "test"):
        checked(student / f"{ADAPTED}-{split}.npy", note[f"{split}_sha256"])
    if note["mode"] != "temporal" or note["fit_feeds"] != 7492 or note["held_feeds"] != 6880:
        raise ValueError("The adaptation did not use the fixed pilot dates")
    return note


def standalone(student, run):
    adaptation = adapted(student)
    folder = run / "standalone"
    note = read_json(folder / "standalone.json")
    if note["model"] != ADAPTED or any(note["prediction_sha256"][s] != adaptation[f"{s}_sha256"]
                                       for s in ("val", "test")):
        raise ValueError("The standalone file uses a different adapter")
    path = checked(folder / "submission.parquet", note["submission"]["sha256"])
    return path, note


def temporal(student, run):
    folder = run / "tree"
    note_path = folder / "tree-temporal.json"
    note = read_json(note_path)
    if note["chosen"] != "fdx_logits" or len(note["feature_names"]) != 109 or note["fit_feeds"] != 7492:
        raise ValueError("Temporal results differ from the fixed 109-feature arm")
    checked(student / "fdx-val.npy", note["val_features"]["fdx_scores_sha256"])
    path = checked(folder / "tree-temporal-val.parquet", note["val_sha256"])
    return path, note, digest(note_path)


def oof(student, run):
    _, _, temporal_sha = temporal(student, run)
    folder = run / "tree"
    note_path = folder / "tree-oof.json"
    note = read_json(note_path)
    if note["temporal_report_sha256"] != temporal_sha or note["chosen"] != "fdx_logits" or len(note["folds"]) != 5:
        raise ValueError("OOF forecasts and temporal feature arm differ")
    checked(student / "fdx-test.npy", note["test_features"]["fdx_scores_sha256"])
    path = checked(folder / "tree-oof-val.parquet", note["val_sha256"])
    checked(folder / "submission-tree.parquet", note["submission_sha256"])
    checked(folder / "tree-test-raw.parquet", note["raw_test_sha256"])
    return path, note, digest(note_path)


def public(student, run):
    _, note, note_sha = oof(student, run)
    receipt = read_json(run / "public/receipt.json")
    source = receipt["replacement"]
    if (source["kind"] != "tree" or source["receipt_sha256"] != note_sha or source["sha256"] != note["submission_sha256"]
            or not receipt["old_both_stages_score_bits_verified"] or not receipt["integer_rank_replay"]):
        raise ValueError("The two-stage rank blend does not use the completed tree run")
    return checked(run / "public/submission.parquet", receipt["submission_sha256"]), receipt


def roster_proof(run, scaled, pilot):
    from ..fdx_pilot.train import training_indices

    table = pl.read_parquet(FLAT / "train/feeds.parquet", columns=["feed_id", "timestamp", "M", "H"])
    seed = STUDENT_ARGS["sample_seed"]
    old = training_indices(len(table), pilot["feeds"], seed)
    new = training_indices(len(table), scaled["feeds"], seed)
    count = int(np.isin(old, new, assume_unique=True).sum())
    selected = table[new]
    for training, indices in ((pilot, old), (scaled, new)):
        if hashlib.sha256(indices.astype("<i8", copy=False)).hexdigest() != training["feed_indices_sha256"]:
            raise ValueError("Regenerated train indices differ from the trained student manifest")
    if count != len(old) or selected["M"].sum() != scaled["candidates"] or table[old]["M"].sum() != pilot["candidates"]:
        raise ValueError("The 1% train sample and candidate counts must be nested in the 20% sample")
    probability_file = CACHE / "fdx16p20/artifacts/exploration/train_prandom.npz"
    with np.load(probability_file, allow_pickle=False) as data:
        if not np.array_equal(data["fidx"], np.arange(len(table))):
            raise ValueError("Train exploration probabilities do not follow the official feed order")
        exploration = int(np.count_nonzero((data["p_random"][new] > 0.5) & (selected["M"].to_numpy() >= 50)))
    proof = dict(train_feeds_total=len(table), selected_feeds=len(new), fraction=len(new) / len(table),
                 selected_candidates=scaled["candidates"], total_candidates=int(table["M"].sum()),
                 percent_candidates=scaled["candidates"] / table["M"].sum() * 100, seed=seed,
                 selected_feed_indices_sha256=scaled["feed_indices_sha256"],
                 selected_feed_ids_sha256=hashlib.sha256(selected["feed_id"].to_numpy().astype("<i4", copy=False)).hexdigest(),
                 overlap_with_32768_pilot=count, blocks=int(1 + np.count_nonzero(np.diff(new) != 1)),
                 selected_min_timestamp=int(selected["timestamp"].min()), selected_max_timestamp=int(selected["timestamp"].max()),
                 exploration_feeds=exploration, history_rows=int(selected["H"].to_numpy().clip(1, STUDENT_ARGS["history"]).sum()))
    prior = run / "roster.json"
    if prior.is_file() and read_json(prior) != proof:
        raise ValueError("Regenerated sample differs from the pretraining roster receipt")
    return proof


def phase_scores(label, one, twenty, scorer):
    from avito_ranker.metrics import ndcg_per_feed

    old_path, old_report, _ = one
    new_path, new_report, _ = twenty
    pilot = verify.prediction_columns(old_path, ["control", "score"]).sort(verify.KEYS)
    scaled = verify.prediction_columns(new_path, ["control", "score"]).sort(verify.KEYS)
    if not pilot.select(verify.KEYS).equals(scaled.select(verify.KEYS)):
        raise ValueError(f"The two {label} candidate rosters differ")
    verify.compare_bits(pilot["control"], scaled["control"])
    if label == "oof":
        historical = verify.prediction_columns(HISTORICAL, ["score"]).sort(verify.KEYS)
        if not pilot.select(verify.KEYS).equals(historical.select(verify.KEYS)):
            raise ValueError("Historical OOF candidate keys differ")
        verify.compare_bits(pilot["control"], historical["score"])
    aligned = pilot.rename({"control": MODELS[0], "score": MODELS[1]}).with_columns(scaled["score"].alias(MODELS[2]))
    _, panels = verify.roster(aligned, verify.RAW)
    meta = pl.read_parquet(FLAT / "val" / "feeds.parquet", columns=["feed_id", "user_id"])
    waves = {}
    for wave, panel in panels.items():
        panel = panel.sort(verify.KEYS)
        row_feeds = panel["feed_id"].to_numpy()
        starts = np.r_[0, np.flatnonzero(row_feeds[1:] != row_feeds[:-1]) + 1]
        sizes = np.diff(np.r_[starts, len(panel)])
        groups = panel[starts].select("feed_id").join(meta, on="feed_id", how="left", validate="1:1", maintain_order="left")
        if groups["user_id"].null_count():
            raise ValueError("Missing buyer IDs for validation bootstrap")
        ids, buyers = (groups[name].to_numpy() for name in ("feed_id", "user_id"))
        targets = panel["target"].to_numpy()
        per_feed, metrics = {}, {}
        for model in MODELS:
            per_feed[model] = ndcg_per_feed(panel[model].to_numpy(), targets, starts, sizes)
            metrics[model] = scorer(panel.select("feed_id", "target", pl.col(model).alias("score")))
            np.testing.assert_allclose(metrics[model]["ndcg"], per_feed[model].mean(), atol=1e-10, rtol=0)
        for model, report in zip(MODELS[1:], (old_report, new_report), strict=True):
            if reference := verify.report_wave(report, wave):
                column = "selected" if label == "oof" else "fdx_logits"
                np.testing.assert_allclose([metrics[model]["ndcg"], metrics["historical"]["ndcg"]],
                                           [reference["ndcg"][column], reference["ndcg"]["control"]], atol=1e-10, rtol=0)
        pairs = {}
        for new, old in COMPARISONS:
            delta = per_feed[new] - per_feed[old]
            pairs[f"{new}_minus_{old}"] = {
                "delta_ndcg": float(delta.mean()), "buyer_cluster_ci95": bootstrap(delta, buyers, ids, 224061),
                "better_feeds": int((delta > 1e-12).sum()), "worse_feeds": int((delta < -1e-12).sum()),
            }
        waves[wave] = {"feeds": len(starts), "rows": len(panel), "official_metrics": metrics, "paired": pairs}
    return {"pilot_val_sha256": old_report["val_sha256"], "scaled_val_sha256": new_report["val_sha256"],
            "historical_control_score_bits_match": True, "waves": waves}


def package(args):
    from .public import STAGES, keyed_score_sha256

    reference = trained(args.pilot_student, 32_768)
    scaled = trained(args.student, 630_242)
    roster = roster_proof(args.run, scaled, reference)
    old_adapted, new_adapted = (adapted(folder) for folder in (args.pilot_student, args.student))
    for key in ("recipe", "extras", "scoring", "max_history", "trajectory_encoder"):
        if old_adapted[key] != new_adapted[key]:
            raise ValueError(f"The standalone adapter protocol differs between training scales at {key}")
    old_temporal, old_oof = temporal(args.pilot_student, args.pilot_run), oof(args.pilot_student, args.pilot_run)
    new_temporal, new_oof = temporal(args.student, args.run), oof(args.student, args.run)
    for key in ("fit_sha256", "prior_control_sha256", "gate_sha256", "feature_names", "rounds", "shrinkage", "fit_parameters"):
        if old_temporal[1][key] != new_temporal[1][key]:
            raise ValueError(f"The tree protocol differs between training scales at {key}")
    for old_fold, new_fold in zip(old_oof[1]["folds"], new_oof[1]["folds"], strict=True):
        for key in ("train_sha256", "held_sha256"):
            if old_fold[key] != new_fold[key]:
                raise ValueError("The five OOF buyer rosters differ between runs")
    for field, a, b in (("val_features", old_temporal, new_temporal), ("test_features", old_oof, new_oof)):
        old_inputs, new_inputs = ({k: v for k, v in run[1][field].items() if k != "fdx_scores_sha256"} for run in (a, b))
        if old_inputs != new_inputs:
            raise ValueError(f"Different frozen context or trajectory feature sources for {field}")
    scorer, signature = validation.organizer_scorer(verify.OFFICIAL_ZIP)
    comparison = {"chronological": phase_scores("chronological", old_temporal, new_temporal, scorer),
                  "oof": phase_scores("oof", old_oof, new_oof, scorer)}
    template = verify.RAW / "sample_submission.parquet"
    ensemble, ensemble_note = public(args.student, args.run)
    if ensemble_note["stages"] != STAGES:
        raise ValueError("Unexpected coefficients in the archived public blend")
    ensemble_proof = verify.verify_submission(ensemble, template, None, "score", ensemble_note["submission_sha256"])
    if keyed_score_sha256(pl.read_parquet(ensemble).sort(verify.KEYS)) != ensemble_note["final_raw_keyed_score_sha256"]:
        raise ValueError("The final saved blend differs from its original raw keyed scores")
    ensemble_proof.update(score_bits_verified=True, previous_public_ndcg=ensemble_note["previous_public_ndcg"],
                          public_ndcg=None, validation_ndcg=None, stages=STAGES,
                          changes_vs_champion=ensemble_note["changes_vs_champion"])
    tree = args.run / "tree/submission-tree.parquet"
    tree_proof = verify.verify_submission(tree, template, args.run / "tree/tree-test-raw.parquet",
                                          "score", new_oof[1]["submission_sha256"])
    direct, direct_note = standalone(args.student, args.run)
    direct_proof = verify.verify_submission(direct, template, None, "score", direct_note["submission"]["sha256"])
    direct_path = args.run / "standalone/comparison.json"
    direct_comparison = read_json(direct_path)
    certificate = direct_comparison["submission"]
    if (direct_comparison["organizer_scorer_sha256"] != signature
            or certificate["sha256"] != direct_proof["sha256"] or certificate["rows"] != direct_proof["rows"]
            or Path(certificate["file"]).resolve() != direct.resolve() or not certificate["score_bits_verified"]):
        raise ValueError("Standalone forecast differs from the independent score verification")
    if direct_comparison["comparisons"]["adapted"]["val_sha256"] != {
        "pilot": old_adapted["val_sha256"], "candidate": new_adapted["val_sha256"],
    }:
        raise ValueError("Standalone comparison uses a different adapter's validation predictions")
    direct_proof.update(score_bits_verified=True, comparison_sha256=digest(direct_path), comparison=direct_comparison)
    files = {"submission.parquet": (ensemble, ensemble_proof), "submission-lambdamart.parquet": (tree, tree_proof),
             "submission-fdx.parquet": (direct, direct_proof)}
    result = {"training": {"fdx_1pct": reference, "fdx_20pct": scaled, "roster_20pct": roster},
              "organizer_scorer_sha256": signature, "comparisons": comparison,
              "submissions": {name: {**proof, "published_file": str((args.out / name).resolve())}
                              for name, (_, proof) in files.items()},
              "full_ensemble_validation_limit": "Candidate-level SWA512 validation forecasts were not available."}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        staged = Path(tmp) / args.out.name
        staged.mkdir()
        for name, (source, proof) in files.items():
            shutil.copyfile(source, staged / name)
            checked(staged / name, proof["sha256"])
        write_json(staged / "metrics.json", result)
        if args.out.exists():
            # The manifest is updated after all copy checks and after the submissions.
            for name in (*files, "metrics.json"):
                (staged / name).replace(args.out / name)
        else:
            staged.replace(args.out)
    print(args.out.resolve(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", type=Path, default=CACHE / "fdx-20pct")
    parser.add_argument("--run", type=Path, default=CACHE / "fdx-transfer-20pct")
    parser.add_argument("--pilot-student", type=Path, default=CACHE / "fdx-pilot-dec02")
    parser.add_argument("--pilot-run", type=Path, default=CACHE / "fdx-transfer-replay")
    parser.add_argument("--out", type=Path, default=HERE / "result-20pct")
    parser.add_argument("--check", choices=("student", "adapted", "standalone", "temporal", "oof", "public"))
    args = parser.parse_args()
    if args.check:
        try:
            if args.check == "student":
                trained(args.student, 630_242)
            elif args.check == "adapted":
                adapted(args.student)
            else:
                {"standalone": standalone, "temporal": temporal, "oof": oof, "public": public}[args.check](args.student, args.run)
        except (FileNotFoundError, KeyError, ValueError, RuntimeError) as exc:
            parser.exit(1, f"{args.check} needs work: {exc}\n")
        return
    package(args)


if __name__ == "__main__":
    main()

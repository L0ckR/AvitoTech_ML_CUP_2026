"""Train H1 from group-OOF base scores after the full-train campaign completes."""

import argparse
import hashlib
import json
import random
import sys
import time
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import joblib
import lightgbm as lgb
import numpy as np
import polars as pl
import torch
from catboost import CatBoostClassifier, Pool
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CORE = next(parent for parent in Path(__file__).resolve().parents if (parent / "neural_data.py").is_file())
sys.path.insert(0, str(CORE))
from evaluate import ranking_metrics, write_submission
from item_priors import add_item_priors
from neural_data import FeedData
from neural_model import HistoryRanker
from neural_train import FIT_END, TUNE_END, amp_dtype, loader, predictions, train_epoch
from h1_features import FEATURES, feed_geometry, group_folds, mirrored_training_pairs, swapped_scores

KEYS = ["feed_id", "item_id"]
SEEDS = [666, 42, 2026]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def tree_scores(model, frame, names, threads):
    if isinstance(model, CatBoostClassifier):
        return np.asarray(model.predict(Pool(frame.select(names), cat_features=["category_id"], thread_count=threads),
                                        prediction_type="RawFormulaVal"), dtype=np.float32)
    return np.asarray(model.predict(frame.select(pl.col(names).cast(pl.Float32)).to_numpy(),
                                    num_threads=threads), dtype=np.float32)


def join_scores(base, source, name):
    result = base.join(source.select(*KEYS, pl.col("score").alias(name)), on=KEYS, how="left", validate="1:1", maintain_order="left")
    if result[name].null_count() or not result[name].is_finite().all():
        raise ValueError(f"Missing or invalid {name} predictions")
    return result


def main_scores(main, filename, base):
    for seed in SEEDS:
        base = join_scores(base, pl.read_parquet(main / f"seed-{seed}" / filename), f"nn_{seed}")
    return base


def rerank(frame, estimator=None, collect_pairs=False):
    outputs, training, audits = [], [], []
    for part in frame.sort(KEYS).partition_by("feed_id", maintain_order=True):
        fid = part["feed_id"][0]
        order, pairs, features, audit = feed_geometry(part.select([f"nn_{seed}" for seed in SEEDS]).to_numpy(),
                                                     part["catboost"].to_numpy(), part["lightgbm"].to_numpy(),
                                                     part["item_id"].to_numpy())
        decisions = estimator.decision_function(features) if estimator is not None and len(features) else np.zeros(len(features))
        outputs.append(part.select(*KEYS).with_columns(pl.Series("baseline", swapped_scores(order, pairs, np.zeros(len(pairs)))),
                                                      pl.Series("score", swapped_scores(order, pairs, decisions))))
        audits.append({"feed_id": fid, **audit, "swapped_pairs": int((decisions < 0).sum())})
        if collect_pairs:
            x, y, weights = mirrored_training_pairs(features, pairs, part["target"].to_numpy())
            if len(y):
                training.append(pl.DataFrame(x, schema=FEATURES).with_columns(pl.Series("target", y),
                                                                             pl.Series("weight", weights), pl.lit(fid).alias("feed_id")))
    return pl.concat(outputs), pl.concat(training) if training else None, pl.DataFrame(audits)


def feed_metrics(frame, score):
    result = []
    for part in frame.sort(KEYS).partition_by("feed_id", maintain_order=True):
        value = ranking_metrics(part["feed_id"], part["target"], part[score])["ndcg"]
        result.append({"feed_id": part["feed_id"][0], score: value})
    return pl.DataFrame(result)


def compare(frame):
    per_feed = feed_metrics(frame, "baseline").join(feed_metrics(frame, "score"), on="feed_id", validate="1:1")
    per_feed = per_feed.join(frame.select("feed_id", "user_id", "tuning").unique(), on="feed_id", validate="1:1")
    results = {}
    for name, value in [("tuning", True), ("late", False)]:
        selected = per_feed.filter(pl.col("tuning") == value)
        delta = (selected["score"] - selected["baseline"]).to_numpy()
        results[name] = {"feeds": len(selected), "baseline_ndcg": float(selected["baseline"].mean()),
                         "candidate_ndcg": float(selected["score"].mean()), "delta": float(delta.mean()),
                         "improved_feeds": int((delta > 0).sum()), "degraded_feeds": int((delta < 0).sum())}
    return results, per_feed


def assert_main_parity(frame, main_path):
    expected = pl.read_parquet(main_path, columns=[*KEYS, "score"])
    if len(frame) != len(expected):
        raise ValueError("Main ensemble candidate count differs")
    joined = frame.select(*KEYS, "baseline").join(expected, on=KEYS, how="left", validate="1:1")
    if joined["score"].null_count() or not (joined["baseline"] == joined["score"]).all():
        raise ValueError("Reconstructed no-swap order differs from exact main ensemble")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--main-run", type=Path, required=True)
    parser.add_argument("--tree-bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=Path(__file__).with_name("protocol.json"))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    campaign = json.loads((args.main_run / "campaign.json").read_text())
    if campaign["state"] != "completed" or campaign["seeds"] != SEEDS:
        raise ValueError("H1 may run only after the requested full-train three-seed campaign completes")
    if not torch.cuda.is_available():
        raise RuntimeError("H1 base-model OOF training expects authorized Kaggle CUDA")
    protocol = json.loads(args.protocol.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    torch.set_num_threads(args.threads)
    manifest = json.loads((args.tree_bundle / "manifest.json").read_text())
    components = {c["kind"]: c for c in manifest["components"]}
    cb_entry, lgb_entry = components["catboost_classifier"], components["lightgbm"]
    full_cb = CatBoostClassifier().load_model(str(args.tree_bundle / cb_entry["model"]))
    full_lgb = lgb.Booster(model_file=str(args.tree_bundle / lgb_entry["model"]))
    if full_cb.feature_names_ != cb_entry["features"] or full_lgb.feature_name() != lgb_entry["features"]:
        raise ValueError("Tree manifest feature order differs from the released models")
    tree_report = json.loads((args.tree_bundle / "report.json").read_text())
    # The bundled LightGBM is the released production-only model, never fit on randomized labels.
    if "lightgbm_binned" not in tree_report["training"]:
        raise ValueError("Missing production LightGBM provenance")
    if not tree_report["training"]["lightgbm_binned"]["shards"]:
        raise ValueError("LightGBM provenance must identify production shards")
    for entry in (cb_entry, lgb_entry):
        if digest(args.tree_bundle / entry["model"]) != tree_report["sha256"][entry["model"]]:
            raise ValueError("Tree bundle differs from the released model provenance")
    cb_params = full_cb.get_params()
    if full_cb.tree_count_ != 240:
        raise ValueError("Unexpected released CatBoost tree count")
    report = {"state": "running", "protocol_sha256": digest(args.protocol), "source_sha256": digest(__file__),
              "main_campaign_sha256": digest(args.main_run / "campaign.json"), "seed_epochs": {}, "oof": [],
              "catboost_fixed_params": cb_params, "meta_features": FEATURES,
              "tree_model_hashes": {entry["model"]: digest(args.tree_bundle / entry["model"]) for entry in (cb_entry, lgb_entry)},
              "tree_manifest_sha256": digest(args.tree_bundle / "manifest.json"),
              "tree_provenance_sha256": digest(args.tree_bundle / "report.json"),
              "source_hashes": {str(path.name): digest(path) for path in
                                [Path(__file__), Path(__file__).with_name("h1_features.py"),
                                 *[CORE / name for name in ("neural_data.py", "neural_model.py", "neural_train.py", "evaluate.py", "item_priors.py")]]},
              "versions": {name: version(name) for name in ("torch", "numpy", "polars", "scikit-learn", "catboost", "lightgbm", "joblib")}}
    priors = pl.read_parquet(args.prepared / "priors/item_priors.parquet")
    frame = add_item_priors(pl.read_parquet(sorted((args.prepared / "features/val").glob("*.parquet"))), priors)
    frame = frame.sort("feed_id", "item_id")
    checkpoints = {seed: torch.load(args.main_run / f"seed-{seed}" / "pretrained.pt", map_location="cpu", weights_only=True) for seed in SEEDS}
    first = checkpoints[SEEDS[0]]
    data = FeedData(args.prepared / "val", history_limit=first["model_params"]["history_limit"],
                    features=args.prepared / "features/val", feature_names=first["feature_names"], prior_table=priors)
    fit_indices = np.flatnonzero(data.feeds["timestamp"].to_numpy() <= FIT_END)
    fit_feeds = data.feeds[fit_indices]
    if len(fit_indices) != 7543:
        raise ValueError("Unexpected early-fit split")
    folds, groups = group_folds(fit_feeds["feed_id"].to_numpy(), fit_feeds["user_id"].to_numpy())
    assignment = fit_feeds.with_columns(pl.Series("fold", folds), pl.Series("user_group", groups))
    assignment.write_parquet(args.output / "folds.parquet", compression="zstd")
    fit_frame = frame.join(assignment.select("feed_id", "fold"), on="feed_id", how="inner", validate="m:1").sort(KEYS)
    base = fit_frame.select(*KEYS, "target", "user_id")
    for seed in SEEDS:
        checkpoint = checkpoints[seed]
        main_report = json.loads((args.main_run / f"seed-{seed}" / "run.json").read_text())
        if main_report["state"] != "completed" or main_report["config"]["seed"] != seed:
            raise ValueError("Incomplete or mismatched main seed run")
        epochs = main_report["selected_epoch"]
        report["seed_epochs"][str(seed)] = epochs
        if checkpoint["epoch"] != 0 or checkpoint["feature_names"] != data.feature_names:
            raise ValueError("OOF initialization must be the production-only checkpoint with matching features")
        data.set_normalization(checkpoint["normalization"])
        held_predictions = []
        for fold in range(3):
            torch.manual_seed(seed + 1009 * fold)
            np.random.seed(seed + 1009 * fold)
            random.seed(seed + 1009 * fold)
            train_indices, held_indices = fit_indices[folds != fold], fit_indices[folds == fold]
            assert not set(groups[folds != fold]) & set(groups[folds == fold])
            model = HistoryRanker(**checkpoint["model_params"]).cuda()
            model.load_state_dict(checkpoint["state_dict"])
            config = main_report["config"]
            options = SimpleNamespace(batch_size=config["batch_size"], device="cuda", loss=config["loss"])
            optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["schedule_epochs"] or config["epochs"],
                                                                  eta_min=config["learning_rate"] * .1)
            scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype("cuda") == torch.float16)
            for epoch in range(epochs):
                loss = train_epoch(model, loader(data, train_indices, options, shuffle=True), optimizer, options, scaler=scaler)
                scheduler.step()
                print(json.dumps({"stage": "oof_nn", "seed": seed, "fold": fold, "epoch": epoch + 1, "loss": loss}), flush=True)
            output = predictions(model, data, held_indices, options)
            held_predictions.append(output)
            torch.save({"state_dict": model.state_dict(), "model_params": checkpoint["model_params"],
                        "normalization": checkpoint["normalization"], "feature_names": data.feature_names,
                        "epoch": epochs}, args.output / f"oof-nn-seed-{seed}-fold-{fold}.pt")
            report["oof"].append({"seed": seed, "fold": fold, "train_feeds": len(train_indices),
                                  "held_feeds": len(held_indices), "epochs": epochs,
                                  "production_checkpoint_sha256": digest(args.main_run / f"seed-{seed}" / "pretrained.pt")})
            save_json(args.output / "run.json", report)
            del model, optimizer, scheduler, scaler
        output = pl.concat(held_predictions)
        if len(output) != len(base):
            raise ValueError("OOF NN coverage mismatch")
        output.write_parquet(args.output / f"oof_nn_seed-{seed}.parquet", compression="zstd")
        base = join_scores(base, output, f"nn_{seed}")
    cb_predictions = []
    cb_params.update(thread_count=args.threads, devices="0", task_type="GPU", verbose=False, allow_writing_files=False)
    for fold in range(3):
        train, held = fit_frame.filter(pl.col("fold") != fold), fit_frame.filter(pl.col("fold") == fold)
        model = CatBoostClassifier(**cb_params)
        model.fit(Pool(train.select(cb_entry["features"]), label=train["target"], group_id=train["feed_id"],
                       cat_features=["category_id"], thread_count=args.threads), verbose=False)
        model.save_model(str(args.output / f"oof-catboost-fold-{fold}.cbm"))
        cb_predictions.append(held.select(KEYS).with_columns(pl.Series("score", tree_scores(model, held, cb_entry["features"], args.threads))))
        print(json.dumps({"stage": "oof_catboost", "fold": fold, "train_feeds": train["feed_id"].n_unique(),
                          "held_feeds": held["feed_id"].n_unique()}), flush=True)
    cb_oof = pl.concat(cb_predictions)
    cb_oof.write_parquet(args.output / "oof_catboost.parquet", compression="zstd")
    base = join_scores(base, cb_oof, "catboost")
    base = base.join(fit_frame.select(KEYS).with_columns(pl.Series("lightgbm", tree_scores(full_lgb, fit_frame, lgb_entry["features"], args.threads))),
                     on=KEYS, validate="1:1")
    _, pairs, audit = rerank(base, collect_pairs=True)
    audit.write_parquet(args.output / "oof_gate_audit.parquet", compression="zstd")
    if pairs is None or len(pairs) < 2 * protocol["meta_training"]["minimum_informative_pairs"]:
        raise ValueError("Too few informative OOF near-tie pairs for the frozen protocol")
    pairs.write_parquet(args.output / "oof_meta_pairs.parquet", compression="zstd")
    estimator = make_pipeline(StandardScaler(with_mean=False),
                              LogisticRegression(C=.1, fit_intercept=False, solver="lbfgs", max_iter=2000, tol=1e-8))
    estimator.fit(pairs.select(FEATURES).to_numpy(), pairs["target"].to_numpy(),
                  standardscaler__sample_weight=pairs["weight"].to_numpy(), logisticregression__sample_weight=pairs["weight"].to_numpy())
    joblib.dump(estimator, args.output / "reranker.joblib")
    report["meta_training"] = {"mirrored_pairs": len(pairs), "informative_feeds": pairs["feed_id"].n_unique(),
                               "coefficients_scaled": estimator[-1].coef_[0].tolist(), "iterations": estimator[-1].n_iter_.tolist()}
    validation = frame.filter(pl.col("timestamp") > FIT_END).with_columns((pl.col("timestamp") <= TUNE_END).alias("tuning"))
    validation = main_scores(args.main_run, "validation_predictions.parquet", validation.select(*KEYS, "target", "user_id", "tuning"))
    source_validation = frame.filter(pl.col("timestamp") > FIT_END)
    tree_validation = source_validation.select(KEYS).with_columns(
        pl.Series("catboost", tree_scores(full_cb, source_validation, cb_entry["features"], args.threads)),
        pl.Series("lightgbm", tree_scores(full_lgb, source_validation, lgb_entry["features"], args.threads)))
    validation = validation.join(tree_validation, on=KEYS, validate="1:1", maintain_order="left")
    scored, _, audit = rerank(validation, estimator)
    assert_main_parity(scored, args.main_run / "ensemble-validation.parquet")
    scored = scored.join(validation.select(*KEYS, "target", "tuning", "user_id"), on=KEYS, validate="1:1")
    scored.write_parquet(args.output / "validation_predictions.parquet", compression="zstd")
    report["candidate"], per_feed = compare(scored)
    report["both_slices_positive"] = all(metric["delta"] > 0 for metric in report["candidate"].values())
    report["statistical_analysis"] = "joint_analysis.py applies bootstrap5000, signflip19999 and family2 Holm using max(tune,late) p"
    per_feed.write_parquet(args.output / "validation_per_feed.parquet", compression="zstd")
    per_feed.select("feed_id", "tuning", pl.col("baseline").alias("baseline_ndcg"),
                    pl.col("score").alias("candidate_ndcg"),
                    pl.when(pl.col("user_id") > 0).then(pl.col("user_id").cast(pl.Int64))
                    .otherwise(-pl.col("feed_id").cast(pl.Int64) - 1).alias("user_cluster"))\
        .write_parquet(args.output / "per_feed.parquet", compression="zstd")
    audit.write_parquet(args.output / "validation_gate_audit.parquet", compression="zstd")
    selected = report["candidate"]["tuning"]["delta"] > 0
    report["selected_h1"] = selected
    report["selected"] = {name: {"ndcg": metric["candidate_ndcg"] if selected else metric["baseline_ndcg"]}
                           for name, metric in report["candidate"].items()}
    report["gate"] = {"eligible_pairs": int(audit["eligible_pairs"].sum()), "swapped_pairs": int(audit["swapped_pairs"].sum()),
                      "preordinal_adjacent_ties_fraction": float(audit["preordinal_adjacent_ties"].sum() / audit["adjacent_gaps"].sum())}
    test = add_item_priors(pl.read_parquet(sorted((args.prepared / "features/test").glob("*.parquet"))), priors).sort(KEYS)
    test_scores = main_scores(args.main_run, "submission.parquet", test.select(KEYS))
    tree_test = test.select(KEYS).with_columns(pl.Series("catboost", tree_scores(full_cb, test, cb_entry["features"], args.threads)),
                                             pl.Series("lightgbm", tree_scores(full_lgb, test, lgb_entry["features"], args.threads)))
    test_scores = test_scores.join(tree_test, on=KEYS, validate="1:1", maintain_order="left")
    scored, _, test_audit = rerank(test_scores, estimator)
    assert_main_parity(scored, args.main_run / "submission-ensemble.parquet")
    write_submission(scored.select(*KEYS, "score"), args.prepared / "sample_submission.parquet", args.output / "submission-h1-candidate.parquet")
    if not selected:
        scored = scored.with_columns(pl.col("baseline").alias("score"))
    write_submission(scored.select(*KEYS, "score"), args.prepared / "sample_submission.parquet", args.output / "submission.parquet")
    test_audit.write_parquet(args.output / "test_gate_audit.parquet", compression="zstd")
    report.update(state="completed", elapsed_s=round(time.monotonic() - started, 2))
    save_json(args.output / "run.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

"""Transfer frozen production group preferences to early randomized group-head choices.

Run locally from the repository root with python -m experiments.target_039.personal_group_choice.adaptation.train.
The serialized model includes both the production source and the residual boosters.
"""
import json
import shutil
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

from experiments.target_039.personal_group_choice import train as source

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-group-choice-adapt")
MODELS = HERE / "models"
PAIR_KEY = ["feed_id", "group_a", "group_b"]
PARAMS = dict(source.PARAMS, num_leaves=4, max_depth=2, learning_rate=.035, min_data_in_leaf=160, lambda_l2=8.)
ROUNDS = 28
FIXED_WEIGHT = .25


def labeled_features(pairs):
    from experiments.target_039.group_error_budget.duel_fit_transfer import randomized_pairs

    feed, _, fold, user, a, b, ra, rb, na, nb, y = randomized_pairs()
    labels = pl.DataFrame({"feed_id": feed, "group_a": a, "group_b": b, "a_position": ra, "b_position": rb,
                           "a_count": na, "b_count": nb, "target_a": y, "fit_fold": fold, "user_group": user})
    labeled = labels.join(pairs, on=PAIR_KEY, how="left", validate="1:1", maintain_order="left")
    if labeled.null_count().to_numpy().any() or not (labeled["wave"] == 0).all():
        raise ValueError("Early real choices missing from the unlabelled pair feature table")
    for left, right in [("a_position","rank_a"),("b_position","rank_b"),("a_count","size_a"),
                        ("b_count","size_b"),("fit_fold","fold")]:
        np.testing.assert_array_equal(labeled[left].to_numpy(), labeled[right].to_numpy())
    if labeled.group_by("user_group").agg(pl.col("fold").n_unique())["fold"].max() != 1:
        raise ValueError("A buyer cluster occurs in multiple folds")
    return labeled


def feed_weights(frame):
    repeats = frame.select(pl.len().over("feed_id")).to_series().to_numpy()
    weights = 1. / repeats
    return weights / weights.mean()


def rank_advantage(frame):
    return np.log(frame["rank_b"].to_numpy().astype(float)) - np.log(frame["rank_a"].to_numpy().astype(float))


def calibrate_source(x, y, weight, center=(.5, .25)):
    # Both odds are directed towards group A. Weak ridge stabilizes the smaller transfer folds.
    center = np.asarray(center, dtype=float)
    w = weight / weight.sum()
    def loss(coef):
        z = x @ coef
        diff = coef - center
        return w @ (np.logaddexp(0., z)-y*z) + .005*(diff@diff), x.T @ (w*(expit(z)-y)) + .01*diff
    opt = minimize(loss, center, jac=True, bounds=[(0.,None)]*len(center), method="L-BFGS-B",
                   options={"gtol": 1e-9, "ftol": 1e-12})
    if not opt.success:
        raise ValueError(opt.message)
    return opt.x


def odd_booster(model, ab, ba):
    return .5 * (model.predict(ab, raw_score=True, num_threads=3) - model.predict(ba, raw_score=True, num_threads=3))


def fit_adapter(labeled, prior, source_models):
    y = labeled["target_a"].to_numpy()
    weight = feed_weights(labeled)
    advantage = rank_advantage(labeled)
    source_prior = source.source_offset(labeled, prior, False)
    residual = {}
    params = {}
    for arm, prefix in source.INPUT.items():
        ab, ba = source.design(labeled, prefix)
        old = source_prior + odd_booster(source_models[arm], ab, ba)
        features = np.column_stack([advantage, old])
        nuisance, scale = calibrate_source(features, y, weight)
        offset = nuisance*advantage + scale*old
        train = lgb.Dataset(np.vstack([ab, ba]), label=np.r_[y, 1-y],
                            init_score=np.r_[offset, -offset], weight=np.tile(weight, 2))
        residual[arm] = lgb.train(PARAMS, train, num_boost_round=ROUNDS)
        params[arm] = {"source_scale": float(scale), "rank_nuisance": float(nuisance)}
    return prior, source_models, residual, {"arms": params}


def predict_pairs(frame, fitted, arms=("signal",)):
    """Return transferable pair odds. A positive value favours group_a. The rank nuisance is omitted."""
    prior, old_models, residual, manifest = fitted
    if len(frame) == 0:
        return {arm: np.empty(0) for arm in arms}
    if not (frame["group_a"] < frame["group_b"]).all():
        raise ValueError("Pair features must use canonical group order")
    base = source.source_offset(frame, prior, False)
    outputs = {}
    for arm in arms:
        model_arm = "signal" if arm == "own_on_swap" else arm
        prefix = "swap" if arm == "own_on_swap" else source.INPUT[arm]
        cfg = manifest["arms"][model_arm]
        if "features" in cfg:
            expected = [name.replace("own_", "swap_", 1) if arm == "own_on_swap" else name for name in cfg["features"]]
            actual = sorted(k for k in frame.columns if k.startswith("common_"))
            if prefix:
                actual += sorted(k for k in frame.columns if k.startswith(prefix+"_"))
            if expected != actual:
                raise ValueError(f"Mismatched feature names in {arm}")
        ab, ba = source.design(frame, prefix)
        old = base + odd_booster(old_models[model_arm], ab, ba)
        outputs[arm] = cfg["source_scale"]*old + odd_booster(residual[model_arm], ab, ba)
    return outputs


def persist(fitted, anchor, strengths):
    _, _, models, params = fitted
    model_source = MODELS / "source"
    model_source.mkdir(parents=True, exist_ok=True)
    original = source.HERE / "models"
    source_manifest = json.loads((original/"manifest.json").read_text())
    for name in ["manifest.json", *source_manifest["sha256"]]:
        shutil.copyfile(original/name, model_source/name)
    manifest = {"source_dir": "source", "source_manifest_sha256": source.digest(model_source/"manifest.json"),
                "anchor": anchor.tolist(), "strengths": strengths, "fixed_weight": FIXED_WEIGHT, "arms": {}}
    for arm, model in models.items():
        path = MODELS / (arm + ".txt")
        model.save_model(str(path))
        manifest["arms"][arm] = dict(params["arms"][arm], model=path.name, sha256=source.digest(path),
                                     features=source_manifest["arms"][arm]["columns"][:-2])
    (MODELS/"manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False)+"\n")


def load_adapter(directory=MODELS):
    directory = Path(directory)
    manifest = json.loads((directory/"manifest.json").read_text())
    model_source = directory / manifest["source_dir"]
    if source.digest(model_source/"manifest.json") != manifest["source_manifest_sha256"]:
        raise ValueError("Production source manifest checksum mismatch")
    prior, original, _, _ = source.load_models(model_source)
    residual = {}
    for arm, spec in manifest["arms"].items():
        path = directory/spec["model"]
        if source.digest(path) != spec["sha256"]:
            raise ValueError(f"Residual booster checksum mismatch for {arm}")
        residual[arm] = lgb.Booster(model_file=str(path))
    return prior, original, residual, manifest


def duel_diagnostics(frame, estimates):
    y = frame["target_a"].to_numpy()
    advantage = rank_advantage(frame)
    folds = frame["fold"].to_numpy()
    calibrated = np.empty(len(frame))
    for fold in np.unique(folds):
        keep = folds != fold
        coef = calibrate_source(advantage[keep,None], y[keep], feed_weights(frame.filter(keep)), center=(.5,))
        calibrated[~keep] = advantage[~keep]*coef[0]
    estimates = dict(estimates, r02_calibrated=calibrated)
    weight = feed_weights(frame)
    return {arm: {"logloss": float(np.average(np.logaddexp(0., z)-y*z, weights=weight)),
                  "accuracy": float(np.average(np.where(z == 0., .5, (z>0)==y), weights=weight))}
            for arm, z in estimates.items()}


def main():
    WORK.mkdir(exist_ok=True, parents=True)
    path = source.WORK / "randomized.parquet"
    pairs = pl.read_parquet(path)
    folds = (pl.read_parquet(source.OOF/"folds.parquet").select(pl.col("feed_id").cast(pl.Int64), "fold"))
    if "target_a" in pairs or pairs.select(pl.struct(PAIR_KEY).n_unique()).item() != len(pairs):
        raise ValueError("Expected unique and blinded randomized group pairs")
    pairs = pairs.join(folds, on="feed_id", how="left", validate="m:1", maintain_order="left")
    if pairs.filter(pl.col("wave") == 0)["fold"].null_count():
        raise ValueError("Missing OOF assignments")
    labeled = labeled_features(pairs.filter(pl.col("wave") == 0))
    prior, trees, _, _ = source.load_models()
    pair_scores = {arm: np.full(len(pairs), np.nan) for arm in source.ARMS}
    masks = pairs["fold"].fill_null(-1).to_numpy()
    wave = pairs["wave"].to_numpy()
    label_folds = labeled["fold"].to_numpy()
    diagnostics = {arm: np.full(len(labeled), np.nan) for arm in ["r02_rank", *source.INPUT]}
    fold_report = []
    for split in (0,1,2):
        train = labeled.filter(label_folds != split)
        valid = labeled.filter(label_folds == split)
        fitted = fit_adapter(train, prior, trees)
        take = (masks == split) & (wave == 0)
        scores = predict_pairs(pairs.filter(take), fitted, source.ARMS)
        for arm in source.ARMS:
            pair_scores[arm][take] = scores[arm]
        z = predict_pairs(valid, fitted, source.INPUT)
        advantage = rank_advantage(valid)
        diagnostics["r02_rank"][label_folds == split] = advantage
        for arm in source.INPUT:
            diagnostics[arm][label_folds == split] = fitted[3]["arms"][arm]["rank_nuisance"]*advantage + z[arm]
        fold_report.append({"fold": split, "fit_pairs": len(train), "validation_pairs": len(valid),
                            "fit_feeds": train["feed_id"].n_unique(), "validation_feeds": valid["feed_id"].n_unique(),
                            "arms": fitted[3]["arms"]})
        print(f"Completed early user fold {split}", flush=True)
    final_fit = fit_adapter(labeled, prior, trees)
    future = wave > 0
    scores = predict_pairs(pairs.filter(future), final_fit, source.ARMS)
    for arm in source.ARMS:
        pair_scores[arm][future] = scores[arm]
        if not np.isfinite(pair_scores[arm]).all():
            raise ValueError("Incomplete cross-fitted and frozen pair predictions")
    fit, held = source.rosters(pairs, pair_scores)
    if (fit["feed_id"].n_unique(), held["feed_id"].n_unique(), len(held)) != (7533, 6880, 662210):
        raise ValueError("Wrong feed universe")
    anchor, strengths = source.learn_calibration(fit)
    persist(final_fit, anchor, strengths)
    restored = load_adapter()
    replay = predict_pairs(pairs.filter(future), restored, source.ARMS)
    for arm in source.ARMS:
        np.testing.assert_array_equal(replay[arm], scores[arm])
    final = source.order(held, restored[3]["anchor"], restored[3]["strengths"])
    fixed = source.order(held, anchor, {"signal": FIXED_WEIGHT, "swap": FIXED_WEIGHT})
    final.update({k+"_fixed": v for k, v in fixed.items()})
    pred = held.select(*source.KEYS, pl.col("rank").alias("r02_rank")).with_columns(*[pl.Series(k,v) for k,v in final.items()])
    out = WORK/"predictions.parquet"
    stage = out.with_suffix(".partial")
    pred.write_parquet(stage, compression="zstd")
    stage.replace(out)
    report = {"protocol": "Early wave 0 only. Canonical real positive group head versus a group with zero recorded positives, among the first five r02 groups. The original teacher-duel builder requires both groups to have a semantic ID; inference includes fallback groups. Equal feed weights in binary loss. Three buyer-cluster OOF folds on target-domain data. All early feeds for calibrating r02 blend using OOF utilities. Refit heads on all early informative pairs. Fit-time nuisance is log(rank_b/rank_a). Inference omits this term and adds the original monotone r02 anchor once. Same complete-slate queue rules as source.",
              "rounds": ROUNDS, "parameters": PARAMS, "source_calibration": {"ridge": .01, "center": [.5,.25], "bounds": "nonnegative"},
              "fit_folds": fold_report, "early_feeds": fit["feed_id"].n_unique(), "early_real_pairs": len(labeled),
              "early_informative_feeds": labeled["feed_id"].n_unique(), "early_informative_user_groups": labeled["user_group"].n_unique(),
              "early_crossfit_duels": duel_diagnostics(labeled, diagnostics),
              "fit_model": final_fit[3]["arms"], "strengths": strengths, "anchor": anchor.tolist(),
              "fixed_weight_diagnostic": FIXED_WEIGHT, "blinded_holdout_pairs": int(future.sum()),
              "sha256": {"unlabeled_features": source.digest(path), "predictions": source.digest(out),
                         "reload_verified_model_manifest": source.digest(MODELS/"manifest.json")}}
    (HERE/"training.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

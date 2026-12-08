"""Refit the leaf values of a production CatBoost on the randomized choice risk set."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from catboost import CatBoostClassifier, Pool
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

from .audit import HERE, PREPARED, ROOT, R02, TEACHER
from ..choice_expert.evaluate import (
    BINS, FIT_END, TUNE_END, centered, components, official_scorer, ranked_metrics, transfer,
)
from ..exact_covisits.recent.data import HERE as RECENT
from ..exact_covisits.recent.evaluate import arrays
from ..exact_covisits.recent.release import apply, depths
from ..organic_choices.evaluate import baselines
from experiments.neural_fulltrain_20261117.compare import digest, ordinal, paired_bootstrap
from item_priors import add_item_priors

KEYS = ["feed_id", "item_id"]
SEED = 52123
THREADS = 3
RIDGE_LEAF = .005
RIDGE_SCALAR = .008


def checkout(raw, teacher_pool):
    recorded = json.loads((TEACHER / "run.json").read_text())
    assert len(recorded["train_files"]) == 64 and recorded["models"]["catboost_position"]["train_rows"] == 30_712_553
    path = TEACHER / "catboost_position.cbm"
    feature_names = recorded["models"]["catboost_position"]["features"]
    p = Pool(teacher_pool.select(feature_names), cat_features=["category_id"], thread_count=THREADS)
    teacher = CatBoostClassifier().load_model(str(path))
    assert teacher.feature_names_ == feature_names
    leaves = teacher.calc_leaf_indexes(p, thread_count=THREADS)
    n_leaves = teacher.get_tree_leaf_counts().astype(np.int32)
    assert teacher.tree_count_ == 64 and leaves.shape == (len(raw), len(n_leaves))
    assert np.all(leaves < n_leaves)
    indices = np.ascontiguousarray(leaves.astype(np.int32) + np.r_[0, np.cumsum(n_leaves)[:-1]].astype(np.int32))
    values = teacher.get_leaf_values()
    alpha, shift = teacher.get_scale_and_bias()
    true = teacher.predict(p, prediction_type="RawFormulaVal", thread_count=THREADS)
    replay = values[indices].sum(1)*alpha+shift
    np.testing.assert_allclose(replay, true, atol=2e-12, rtol=0.)
    old = pl.read_parquet(TEACHER / "validation_predictions.parquet").sort(KEYS)
    held = (raw["timestamp"] > FIT_END).to_numpy()
    assert raw.filter(held).select(*KEYS, "target").equals(old.select(*KEYS, "target"))
    exact = np.abs(true[held].astype(np.float32) - old["catboost_position"].to_numpy())
    np.testing.assert_allclose(exact.max(), 0., atol=2e-6, rtol=0.)
    return teacher, p, true, indices, {
        "model_sha256": digest(path), "production_shards": len(recorded["train_files"]),
        "production_rows": recorded["models"]["catboost_position"]["train_rows"],
        "trees": teacher.tree_count_, "leaves": int(n_leaves.sum()),
        "original_logit_decomposition_max_error": float(np.max(np.abs(replay-true))),
        "official_held_prediction_replay_max_error": float(np.max(exact)),
    }


def shuffled_path_rows(feed, items, category, teacher):
    # Within a slate/category, rotate whole paths among at most six adjacent
    # teacher scores, keeping every path's full tree tuple intact.
    order = np.lexsort((items, teacher, category, feed))
    code = np.column_stack((feed[order], category[order]))
    marks = np.r_[0, np.flatnonzero((np.diff(code, axis=0) != 0).any(1)) + 1, len(feed)]
    rng = np.random.default_rng(SEED)
    donor = np.arange(len(feed))
    for start, stop in zip(marks[:-1], marks[1:]):
        for a in range(start, stop, 6):
            block = order[a:min(a+6, stop)]
            if len(block) > 1:
                donor[block] = np.roll(block, int(rng.integers(1, len(block))))
    np.testing.assert_array_equal(feed, feed[donor])
    np.testing.assert_array_equal(category, category[donor])
    return donor


class ListNet:
    """One softmax per feed, weighted by the exact positive discount mass."""

    def __init__(self, feed, labels):
        self.starts, self.sizes = components(feed)
        y = labels.astype(np.float64)
        pos = np.add.reduceat(y, self.starts).astype(np.int64)
        inv = 1/np.cumsum(1/np.log2(np.arange(pos.max())+2.))
        self.y = y*np.repeat(inv[pos-1], self.sizes)
        self.mass = np.add.reduceat(self.y, self.starts)
        self.total = self.mass.sum()
        self.row_mass = np.repeat(self.mass, self.sizes)

    def loss_and_grad(self, pred):
        stable = pred-np.repeat(np.maximum.reduceat(pred, self.starts), self.sizes)
        exp = np.exp(stable)
        denom = np.add.reduceat(exp, self.starts)
        logloss = (self.mass @ np.log(denom)-self.y @ stable)/self.total
        grad = (self.row_mass*exp/np.repeat(denom, self.sizes)-self.y)/self.total
        return logloss, grad

    def project(self, anchor, x, lam):
        ridge = float(lam)

        def obj(theta):
            loss, grad = self.loss_and_grad(anchor+x@theta)
            return loss + .5*ridge*np.square(theta).sum(), np.asarray(x.T@grad) + ridge*theta

        est = minimize(obj, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B",
                       options={"maxiter": 150, "ftol": 3e-10, "gtol": 2e-7})
        if not est.success:
            raise RuntimeError(est.message)
        at_zero, _ = self.loss_and_grad(anchor)
        chosen, _ = self.loss_and_grad(anchor+x@est.x)
        return est.x, {"iterations": int(est.nit), "initial_training_loss": float(at_zero),
                       "training_loss": float(chosen), "penalized_loss": float(est.fun)}


def design(indices, fit, width):
    selected = np.ascontiguousarray(indices[fit])
    n, trees = selected.shape
    pointer = trees*np.arange(n+1, dtype=np.int32)
    data = np.full(selected.size, 1/np.sqrt(trees), dtype=np.float64)
    return csr_matrix((data, selected.ravel(), pointer), shape=(n, width))


def readout(weights, indices):
    output = np.empty(len(indices))
    for a in range(0, len(indices), 12_288):
        s = slice(a, a+12_288)
        output[s] = weights[indices[s]].sum(1)/np.sqrt(indices.shape[1])
    return output


def older_release(frame):
    manifest = json.loads((ROOT / "solution/manifest.json").read_text())
    record = json.loads((ROOT / "solution/report.json").read_text())
    cb = manifest["components"][0]
    model_path = ROOT / "solution" / cb["model"]
    assert digest(model_path) == record["sha256"]["catboost.cbm"]
    cb_model = CatBoostClassifier().load_model(str(model_path))
    priors = pl.read_parquet(ROOT / "solution" / cb["item_priors"])
    hold = frame.filter(pl.col("timestamp") > FIT_END)
    p = add_item_priors(hold, priors)
    pool = Pool(p.select(cb["features"]), cat_features=["category_id"], thread_count=THREADS)
    direct = cb_model.predict(pool, prediction_type="RawFormulaVal", thread_count=THREADS)
    values = np.zeros(len(frame))
    values[(frame["timestamp"] > FIT_END).to_numpy()] = direct
    return values


def changed_leaf_prediction(model, pool, leaf, temperature):
    # CatBoost 1.2.10 loads this archive as a non-solid model. A local JSON
    # round trip lets us change only its leaf values and scale.
    with TemporaryDirectory(prefix="catboost-r-leaf-") as folder:
        old = Path(folder) / "original.json"
        new = Path(folder) / "adapted.json"
        model.save_model(str(old), format="json", pool=pool)
        doc = json.loads(old.read_text())
        old_scale, old_bias = model.get_scale_and_bias()
        assert len(doc["oblivious_trees"]) == model.tree_count_
        index = 0
        for tree in doc["oblivious_trees"]:
            n = len(tree["leaf_values"])
            tree["leaf_values"] = leaf[index:index+n].tolist()
            index += n
        assert index == len(leaf)
        doc["scale_and_bias"] = [old_scale*temperature, [old_bias*temperature]]
        new.write_text(json.dumps(doc))
        copy = CatBoostClassifier().load_model(str(new), format="json")
        return copy.predict(pool, prediction_type="RawFormulaVal", thread_count=THREADS)


def run():
    raw, fit, _, base, _ = baselines()
    f, i, y, t, uid = (raw[k].to_numpy() for k in (*KEYS, "target", "timestamp", "user_id"))
    starts, sizes = components(f)
    frame = pl.read_parquet(sorted((PREPARED / "val").glob("*.parquet"))).sort(KEYS)
    verify = [*KEYS, "target", "timestamp", "user_id"]
    assert frame.select(verify).equals(raw.select(verify))
    old_keys, old, recent = arrays("val")
    assert raw.select(KEYS).equals(old_keys.cast(raw.select(KEYS).schema))
    release = json.loads((RECENT / "submission.json").read_text())
    current = apply(base["choice_release"], old, recent, f, release["calibration"]).astype(float)
    model, pool, original, paths, info = checkout(raw, frame)
    print("Exact archive model replay", info, flush=True)
    anchor_original = centered(original, starts, sizes)
    match = shuffled_path_rows(f, i, frame["category_id"].to_numpy(), original)
    print("Leaf control prepared", (match != np.arange(len(f))).sum(), flush=True)
    ordering = ordinal(f, i, original)
    width = np.repeat(sizes, sizes)
    percentile = (ordering-.5)/width
    logit_rank = np.log(percentile/(1-percentile))
    scalar = np.column_stack((anchor_original, centered(logit_rank, starts, sizes)))
    moments = np.std(scalar[fit], axis=0).clip(.01)
    scalar /= moments
    n_present = len(model.get_leaf_values())
    active_fit = ListNet(f[fit], y[fit])
    base_coef, base_receipt = active_fit.project(current[fit], scalar[fit], RIDGE_SCALAR)
    teacher_scale, teacher_receipt = active_fit.project(anchor_original[fit], scalar[fit, :1], RIDGE_SCALAR)
    boosted = current+scalar@base_coef
    original_calibrated = anchor_original + scalar[:, 0]*teacher_scale.item()
    assert 1 + teacher_scale.item()/moments[0] > 0.
    receipt = {"scalar_fit_to_current": base_receipt, "teacher_temperature_fit": teacher_receipt,
               "scalar_coefficients": (base_coef/moments).tolist(),
               "standalone_temperature": float(1+teacher_scale.item()/moments[0]),
               "leaf_ridge": RIDGE_LEAF}
    scores = {"two_periods": current, "teacher_production_cb64": original, "current_plus_teacher_scalar": boosted,
              "released_R_only_catboost": older_release(frame)}
    r02 = pl.read_parquet(R02/"ensemble-validation.parquet").sort(KEYS)
    retained = raw["timestamp"].to_numpy()>FIT_END
    assert r02.select(*KEYS, "target").equals(raw.filter(retained).select(*KEYS, "target"))
    r02_score = np.zeros(len(raw))
    r02_score[retained] = r02["score"].to_numpy()
    scores["r02"] = r02_score
    for name, variant in (("actual", paths), ("shuffled", paths[match])):
        sparse = design(variant, fit, n_present)
        for arm, start_score in (("standalone", original_calibrated), ("current", boosted)):
            fitted, metadata = active_fit.project(start_score[fit], sparse, RIDGE_LEAF)
            dz = readout(fitted, variant)
            receipt["leaf_fit_"+arm+"_"+name] = {**metadata, "nonzero_leaves": int((np.abs(fitted) > 1e-9).sum()),
                                                    "original_or_reassigned_path_rms_update": float(dz.std())}
            out = start_score+dz
            if name == "actual" and arm == "standalone":
                scale0, _ = model.get_scale_and_bias()
                temp = receipt["standalone_temperature"]
                leaf = model.get_leaf_values()+fitted/(scale0*temp*np.sqrt(variant.shape[1]))
                exact = changed_leaf_prediction(model, pool, leaf, temp)
                np.testing.assert_allclose(centered(exact, starts, sizes), centered(out, starts, sizes), atol=3e-12, rtol=0.)
                receipt["max_model_mutation_replay_error"] = float(np.max(np.abs(centered(exact, starts, sizes)-centered(out, starts, sizes))))
            scores[f"{arm}_leaf_{name}"] = out
            print("Fit", arm, name, receipt["leaf_fit_"+arm+"_"+name], flush=True)
    del pool
    metadata = {"rows": len(raw), "fit_rows": int(fit.sum()), "fit_feeds": int(np.unique(f[fit]).size),
        "placebo_rows_assigned_different_donor": int((match != np.arange(len(raw))).sum()),
        "placebo_rows_with_different_leaf_path": int((paths[match] != paths).any(axis=1).sum()),
        "mean_absolute_teacher_logit_donor_distance": float(np.mean(np.abs(original-original[match]))), "teacher": info}
    judge = official_scorer()
    comparison = (("standalone_leaf_actual", "teacher_production_cb64"), ("standalone_leaf_actual", "standalone_leaf_shuffled"),
                  ("current_plus_teacher_scalar", "two_periods"), ("current_leaf_actual", "two_periods"),
                  ("current_leaf_actual", "current_plus_teacher_scalar"), ("current_leaf_actual", "current_leaf_shuffled"))
    weights = json.loads(BINS.read_text())["bins"]
    result = {"metadata": metadata, "fit": receipt, "waves": {}}
    for split, mask in (("early", (t>FIT_END)&(t<=TUNE_END)), ("late", t>TUNE_END)):
        ff, ii, yy = f[mask], i[mask], y[mask]
        s, n = components(ff)
        u = uid[mask][s]
        u = np.where(u>0, u, -ff[s].astype(np.int64)-1)
        diag = ListNet(ff, yy)
        nd, top = {}, {}
        losses = {}
        for label, values in scores.items():
            sc = values[mask]
            nd[label], top[label] = ranked_metrics(sc, ff, ii, yy)
            off = judge(pl.DataFrame({"feed_id": ff, "target": yy, "score": sc.astype(np.float32)}))
            np.testing.assert_allclose(nd[label].mean(), off["ndcg"], atol=1e-12, rtol=0.)
            losses[label] = diag.loss_and_grad(sc)[0] if label != "r02" else None
        expect = release["waves"][split]["public_predecessor"]["all"]["ndcg"]
        np.testing.assert_allclose(nd["two_periods"].mean(), expect, atol=1e-12, rtol=0.)
        diff = {}
        depth_current = depths(current[mask], ff, ii, yy)
        first_depth = np.minimum.reduceat(np.where(yy > 0, depth_current, 500), s)
        for a, b in comparison:
            difference = nd[a]-nd[b]
            h, k = yy[top[a]]>0, yy[top[b]]>0
            diff[a+"_vs_"+b] = {
                **paired_bootstrap(difference, u, count=3000),
                "public_length_weighted_delta": transfer(difference, n, weights),
                "first_fixed": int((h&~k).sum()), "first_lost": int((k&~h).sum()),
                "deep_first_fixed": int((h&~k&(first_depth>=31)).sum()),
            }
        upper = np.maximum.reduce([nd[k] for k in ("two_periods", "current_plus_teacher_scalar", "current_leaf_actual",
                                                   "standalone_leaf_actual", "teacher_production_cb64")])-nd["two_periods"]
        result["waves"][split] = {"feeds": len(n), "candidates": len(ff), "ndcg": {k:float(v.mean()) for k,v in nd.items()},
            "weighted_listnet": losses, "paired": diff,
            "oracle_best_of_actual_proposed_orders_vs_current": float(upper.mean())}
        print(split, result["waves"][split]["ndcg"], flush=True)
    return result


if __name__ == "__main__":
    report = run()
    (HERE / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")

"""Refit the source tree's leaf scores on early random displays with a buyer-held Newton step."""
import json

import lightgbm as lgb
import numba as nb
import numpy as np

from ..dec04_readout.ridge import digest, score, zscore
from ..dec04_stack import scores
from ..dec05_gradient.select import buyer_fold
from ..dec05_history_choice.evaluate import teacher_members
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_views.evaluate import ANCHOR, SOURCE
from ..fdx_pilot import blend
from ..fdx_pilot.adapt import temporal_split
from .trees import OUT, matrix

DEST = OUT / "target-leaves"
PENALTY = 8.0
ARMS = ("actual", "rank_bin_permuted")


@nb.njit
def leaf_totals(leaves, prob, real, permuted, sizes, starts, fit, fold, num_leaves):
    # For one tree the marginal probability of a leaf is the sum of its candidates' probabilities.
    # The categorical log-likelihood per slate gives curvature p_leaf * (1 - p_leaf).
    totals = np.zeros((5, 3, leaves.shape[1], num_leaves))
    for f in fit:
        begin = starts[f]
        end = begin + sizes[f]
        clicks = real[begin:end].sum()
        if clicks == 0:
            continue
        for tree in range(leaves.shape[1]):
            mass = np.zeros(num_leaves)
            for i in range(begin, end):
                leaf = leaves[i, tree]
                mass[leaf] += prob[i]
                totals[fold[f], 0, tree, leaf] += real[i] / clicks
                totals[fold[f], 1, tree, leaf] += permuted[i] / clicks
            for k in range(num_leaves):
                totals[fold[f], 0, tree, k] -= mass[k]
                totals[fold[f], 1, tree, k] -= mass[k]
                totals[fold[f], 2, tree, k] += mass[k] * (1 - mass[k])
    return totals


@nb.njit
def adjust(leaves, coef, fold):
    out = np.zeros((2, len(leaves)), np.float32)
    for i in range(len(leaves)):
        for t in range(leaves.shape[1]):
            for a in range(2):
                out[a,i] += coef[fold[i], a, t, leaves[i,t]] / leaves.shape[1]
    return out


def fit_offsets(leaves, parent, sizes, y, ids, folds, num_leaves):
    start = sizes.cumsum() - sizes
    group = np.repeat(np.arange(len(sizes)), sizes)
    p = np.exp(parent.astype("f8") - np.maximum.reduceat(parent, start)[group])
    p /= np.add.reduceat(p, start)[group]
    shuffled = y.copy()
    rng = np.random.default_rng(413716)
    for f in ids:
        rows = np.argsort(parent[start[f]:start[f]+sizes[f]], kind="stable") + start[f]
        for region in np.array_split(rows, 10):
            shuffled[region] = y[rng.permutation(region)]
    totals = leaf_totals(leaves, p, y, shuffled, sizes, start, ids, folds, num_leaves)
    np.testing.assert_allclose(totals[:, :2].sum(axis=-1), 0, atol=1e-8)
    np.testing.assert_allclose(totals[:, 2].clip(min=0), totals[:, 2], atol=1e-9)
    results = []
    for held in range(6):
        used = totals.sum(axis=0)
        if held != 5:
            used -= totals[held]
        results.append(used[:2] / (used[2] + PENALTY))
    return np.stack(results).astype("f4")


def get_leaves(model, x, max_leaves):
    paths = np.empty((len(x), model.current_iteration()), "u1")
    for start in range(0, len(x), 65536):
        sl = slice(start, start+65536)
        idx = model.predict(x[sl], pred_leaf=True, num_threads=2)
        if idx.min() < 0 or idx.max() >= max_leaves or max_leaves > 256:
            raise ValueError("Leaf index exceeds model dimensions")
        paths[sl] = idx
    return paths


def main():
    val, g, labels, test, keys, masks, _ = split_data()
    table, allowed, _ = temporal_split()
    users, feeds = (val[k].to_numpy() for k in ("user_id", "feed_id"))
    np.testing.assert_array_equal(feeds, table["feed_id"].to_numpy())
    folds = buyer_fold(users, feeds, 5)
    y = labels["target"].to_numpy()
    forbidden = np.r_[users[masks["early"] | masks["late"]], test["user_id"].to_numpy()]
    if np.isin(users[allowed], forbidden[forbidden>0]).any():
        raise ValueError("Evaluation buyer included in target fit")
    ref = json.loads((OUT/"results.json").read_text())
    model = lgb.Booster(model_file=str(OUT/"residual.lgb"))
    num_leaves = max(t["num_leaves"] for t in model.dump_model()["tree_info"])
    DEST.mkdir(exist_ok=True)
    rep = {"tree_sha256":digest(OUT/"residual.lgb"), "fit_feeds":len(allowed),
           "fit_per_fold":[int(np.sum(folds[allowed]!=i)) for i in range(5)],
           "penalty":PENALTY, "transfer_share":.125, "permutation":"within slate and source-score decile"}
    for split, tab in (("val",val), ("test",test)):
        x, n, native, names, rows = matrix(split,tab,teacher_members(split))
        np.testing.assert_array_equal(rows, np.arange(len(x)))
        if model.feature_name() != names:
            raise ValueError("Changed source features")
        parent = native + model.predict(x,num_threads=2).astype("f4")
        leaves = get_leaves(model,x,num_leaves)
        del x
        if split == "val":
            coef = fit_offsets(leaves,parent,n,y,allowed,folds,num_leaves)
            np.save(DEST/"offsets.npy",coef)
        stud = zscore(zscore(np.load(SOURCE/f"early-{split}.npy"),n),n)
        for mode in (("oof","temporal") if split=="val" else ("test",)):
            ff = folds[g] if mode=="oof" else np.full(len(rows),5,"i1")
            delta = adjust(leaves,coef,ff)
            inc = .875*zscore(np.load(ANCHOR/f"{mode}.npy"),n) + .125*stud
            init = inc+.125*(zscore(parent,n)-zscore(native,n))
            own = {k: parent+d for k,d in zip(ARMS,delta,strict=True)}
            vals = {k: inc+.125*(zscore(b,n)-zscore(native,n)) for k,b in own.items()}
            if mode=="test":
                rep["submission"] = blend.serialize_submission(DEST/"submission.parquet",vals["actual"],keys,blend.TEMPLATE)
                break
            mask = masks["all" if mode=="oof" else "late"]
            all_scores = dict(tree=parent, anchor=init, **vals, **{k+"_tree":b for k,b in own.items()})
            pv = {k:score(n,y,b)[mask] for k,b in all_scores.items()}
            met = {}
            for k,b in all_scores.items():
                obs,sig = scores.official_report(labels,b,val,g,{"held":mask})
                np.testing.assert_allclose(obs["held"],pv[k].mean(),rtol=0,atol=2e-10)
                met[k]=obs["held"]
            np.testing.assert_allclose(met["anchor"],ref[mode]["fixed"],atol=2e-10,rtol=0)
            for a,b in (("actual","anchor"),("actual","rank_bin_permuted"),("actual_tree","tree")):
                met[a+"_minus_"+b]=blend.pair(pv[a],pv[b],users[mask],feeds[mask])
            rep[mode],rep["organizer"]=met,sig
            print(mode,met,flush=True)
    (DEST/"results.json").write_text(json.dumps(rep,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()

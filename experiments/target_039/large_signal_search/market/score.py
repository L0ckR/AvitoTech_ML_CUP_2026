"""Test personalized marketplace factors against the deployed ranking and swapped histories."""
import json

import numpy as np
import polars as pl
from scipy.optimize import minimize

from experiments.neural_fulltrain_20261117.compare import ordinal, per_feed_ndcg
from experiments.target_039.learner.fit import OOF, FIT_END, SEEDS, TUNE_END
from experiments.target_039.position_permutation.mid_refit.evaluate import reference
from experiments.target_039.position_permutation.refit.evaluate import official_scorer
from .graph import HERE, RAW_VAL, WORK, embeddings, unit


def history_features(q, qcat, hist, hcat):
    if len(hist) == 0:
        return np.zeros((len(q), 6), dtype=np.float32)
    sims = q @ hist.T
    weight = np.exp2(-np.arange(len(hist), dtype=np.float32) / 16)
    same = qcat[:, None] == hcat
    weight_same = same * weight
    return np.column_stack((sims @ weight / weight.sum(), sims[:, :8].max(1),
                            sims.max(1), (sims * weight_same).sum(1) / weight_same.sum(1).clip(.001),
                            np.where(same, sims, -1).max(1),
                            sims[:, :4].mean(1))).astype(np.float32)


def read_features():
    val = pl.read_parquet(str(RAW_VAL / "impressions/*.parquet"),
        columns=["feed_id", "user_id", "timestamp", "item_id", "item_id__embedding_idx", "category_id", "target",
                 "history__item_id", "history__category_id", "history__item_id__embedding_idx"]).sort("feed_id")
    with np.load(WORK / "factors.npz") as pack:
        ids, counts, exact, ridge = (pack[k] for k in ("ids", "counts", "factors", "ridge"))
    raw = embeddings(RAW_VAL)

    def vectors(items, ix):
        ix = np.asarray(ix, dtype=int)
        cold = unit(raw[ix.clip(0)].astype(np.float32)) @ ridge[:-1] + ridge[-1]
        cold[ix < 0] = 0
        j = np.searchsorted(ids, items).clip(max=len(ids) - 1)
        count = np.where((ids[j] == items) & (np.asarray(items) > 0), counts[j], 0).astype(np.float32)
        alpha = (count / (count + 4))[:, None]
        return unit(alpha * exact[j] + (1 - alpha) * cold), count

    histories, queries, strata = [], [], []
    for i, row in enumerate(val.iter_rows(named=True)):
        cids = np.array(row["item_id"])
        order = np.argsort(cids, kind="stable")
        q, count = vectors(cids[order], np.asarray(row["item_id__embedding_idx"])[order])
        cat = np.asarray(row["category_id"], dtype=int)[order]
        queries.append((q, cat, count))
        hi = np.array(row["history__item_id"],dtype=int)
        _, pos = np.unique(hi, return_index=True)
        pos = np.sort(pos[hi[pos] > 0])[:96]
        hcat = np.asarray(row["history__category_id"], dtype=int)[pos]
        hist, _ = vectors(hi[pos], np.asarray(row["history__item_id__embedding_idx"], dtype=int)[pos])
        histories.append((hist, hcat))
        wave = int(row["timestamp"] > FIT_END) + int(row["timestamp"] > TUNE_END)
        strata.append((wave, int(np.bincount(cat).argmax()), min(3, len(hist)//24)))
    rng = np.random.default_rng(28411)
    donor = np.arange(len(val))
    _, classes = np.unique(strata, axis=0, return_inverse=True)
    for group in np.unique(classes):
        idx = rng.permutation(np.flatnonzero(classes == group))
        donor[idx] = np.roll(idx, 1)
    real, placebo, coverage = [], [], []
    for i, (q, cat, count) in enumerate(queries):
        real.append(history_features(q, cat, *histories[i]))
        placebo.append(history_features(q, cat, *histories[donor[i]]))
        coverage.append(np.log1p(count))
    rows = val.select("feed_id", "timestamp", "user_id", "item_id", "target").explode("item_id","target").sort("feed_id","item_id")
    print("Features prepared", len(rows), flush=True)
    return rows, np.concatenate(coverage), np.vstack(real), np.vstack(placebo)


def fit_model(anchor, y, feeds, features, mask):
    f, y = feeds[mask], y[mask]
    start = np.r_[0, np.flatnonzero(np.diff(f)) + 1]
    n = np.diff(np.r_[start, len(f)])
    positive = y / np.repeat(np.add.reduceat(y, start), n)
    x = features[mask]
    mean, sd = x.mean(0, dtype=np.float64), x.std(0, dtype=np.float64).clip(.05)
    x = np.column_stack((anchor[mask], (x - mean)/sd))
    def loss(w):
        z = x @ w
        exp = np.exp(z - np.repeat(np.maximum.reduceat(z, start), n))
        p = exp / np.repeat(np.add.reduceat(exp, start), n)
        value = -positive @ np.log(p.clip(1e-100)) / len(start)
        penalty = .002 * (w[1:] @ w[1:])
        return value + penalty, x.T @ (p - positive)/len(start) + np.r_[0.,.004*w[1:]]
    sol = minimize(loss, np.r_[.6, np.zeros(x.shape[1]-1)], method="L-BFGS-B", jac=True,
                   bounds=[(.05,4.)] + [(None,None)]*(x.shape[1]-1))
    assert sol.success
    return anchor*sol.x[0] + ((features - mean)/sd) @ sol.x[1:]


def main():
    rows, coverage, real, shuffled = read_features()
    f, item, y, t, u = (rows[c].to_numpy() for c in ("feed_id", "item_id", "target", "timestamp", "user_id"))
    start = np.r_[0, np.flatnonzero(np.diff(f))+1]
    n = np.diff(np.r_[start,len(f)])
    sizes = np.repeat(n,n)
    before = t <= FIT_END
    fit = before & ((u == 0) | ~np.isin(u, np.unique(u[~before & (u>0)])))
    assert len(np.unique(f[fit])) == 7533
    archive, meta, _, incumbent, _, _, _ = reference()
    keylabel = ["feed_id","item_id","target"]
    assert rows.filter(~before).select(keylabel).equals(archive.select(keylabel).cast(rows.select(keylabel).schema))
    rank = np.empty(len(rows),dtype=np.float32)
    part = rows.filter(before).select(keylabel)
    oof = []
    for s in SEEDS:
        stored = pl.read_parquet(OOF / f"oof_nn_seed-{s}.parquet").sort("feed_id","item_id")
        assert part.equals(stored.select(keylabel).cast(part.schema))
        oof.append(ordinal(f[before], item[before], stored["score"].to_numpy()))
    rank[before] = ordinal(f[before],item[before],np.mean(oof,axis=0))
    rank[~before] = incumbent
    q = (rank.astype(float) - .5) / sizes
    anchor = np.log(q/(1-q))
    predictions = {"incumbent":rank}
    for key,x in (("coverage",coverage[:,None]),("own",np.column_stack((coverage,real))),
                  ("donor",np.column_stack((coverage,shuffled)))):
        predictions[key] = ordinal(f,item,fit_model(anchor,y,f,x,fit))
    checks = official_scorer()
    result = {}
    for name, mask in (("early",(t>FIT_END)&(t<=TUNE_END)),("late",t>TUNE_END)):
        nd = {}
        for arm,v in predictions.items():
            _, nd[arm] = per_feed_ndcg(f[mask],y[mask],v[mask])
            official = checks(rows.filter(mask).select("feed_id","target").with_columns(pl.Series("score", v[mask])))
            np.testing.assert_allclose(official["ndcg"], nd[arm].mean(), atol=1e-12,rtol=0)
        delta = nd["own"]-nd["incumbent"]
        result[name] = {"feeds":len(delta), "ndcg": {k:float(z.mean()) for k,z in nd.items()},
                        "own_minus_current": float(delta.mean()), "own_minus_donor": float((nd["own"]-nd["donor"]).mean()),
                        "own_minus_coverage": float((nd["own"]-nd["coverage"]).mean()),
                        "exact_support_rows": int((coverage[mask]>0).sum()), "rows":int(mask.sum()),
                        "top1_changed_feeds": int(((predictions["own"][mask]==sizes[mask]) & (rank[mask]!=sizes[mask])).sum())}
    (HERE / "results.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)


if __name__ == "__main__":
    main()

"""Predict each candidate's two numeric measurements from other items in its slate."""
import json

import numpy as np
import polars as pl
from scipy.linalg import cho_factor, cho_solve

from ..market.graph import RAW_VAL, embeddings
from ...learner.fit import FIT_END, TUNE_END
from .build import HERE, WORK, DIM


def design_bias(category):
    _, groups = np.unique(category, return_inverse=True)
    return np.column_stack((np.ones(len(category)), np.eye(1 + groups.max())[groups]))


def reconstruct(x, v, penalty):
    # Diagonal PRESS formula for ridge. The intercept is effectively unpenalized.
    xx = x.T @ x
    xx.flat[::len(xx)+1] += penalty
    kernel = cho_solve(cho_factor(xx,check_finite=False),x.T,check_finite=False).T
    leverage = (kernel * x).sum(1)
    prediction = kernel @ (x.T @ v)
    return (prediction - leverage[:,None] * v) / (1 - leverage[:,None]).clip(1e-6), leverage


def candidate_features(category, factors, values, base_x, base_prediction):
    x = np.column_stack((base_x, factors))
    penalty = np.r_[1e-5, np.full(base_x.shape[1]-1, 4.), np.full(factors.shape[1], 2.)]
    prediction, leverage = reconstruct(x, values, penalty)
    increment = prediction - base_prediction
    residual = values - prediction
    return np.column_stack((base_prediction, prediction, increment, residual, np.abs(residual),
                            np.prod(residual,axis=1), np.prod(increment,axis=1), leverage)).astype(np.float32)


def main():
    raw_fields = ["f1","f2","f3","f4","f5"]
    lists = ["item_id","item_id__embedding_idx","category_id","target",*raw_fields]
    rows = (pl.read_parquet(str(RAW_VAL / "impressions/*.parquet"),columns=["feed_id","timestamp",*lists])
            .explode(lists).sort("feed_id","item_id"))
    f, item, ts, ix, cat = (rows[k].to_numpy() for k in ("feed_id","item_id","timestamp","item_id__embedding_idx","category_id"))
    values = rows.select(raw_fields).to_numpy().astype(np.float32)
    factors = np.empty((len(item),2 * DIM), np.float32)
    with np.load(WORK/"model.npz") as pack:
        ids, counts, exact, ridge = (pack[k] for k in ("ids","counts","factors","ridge"))
    idx = np.searchsorted(ids,item)
    assert np.array_equal(ids[idx],item)
    count = counts[idx]
    raw = embeddings(RAW_VAL)
    for a in range(0,len(item),16384):
        s = slice(a,a+16384)
        z = raw[ix[s].clip(0)].astype(np.float32)
        z[ix[s]<0] = 0.
        z /= np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-6)
        cold = z @ ridge[:-1] + ridge[-1]
        alpha = (count[s] / (count[s]+8))[:,None]
        latent = alpha * exact[idx[s]] + (1-alpha) * cold
        for j in range(2):
            block = latent[:,j*DIM:(j+1)*DIM]
            block /= np.maximum(np.linalg.norm(block,axis=1,keepdims=True),.025)
        factors[s] = latent
    wave = (ts > FIT_END).astype(int) + (ts > TUNE_END).astype(int)
    freq = np.digitize(count,[1,3,8,24,64,160])
    strata = ((wave*128 + cat) * 7 + freq)
    rng = np.random.default_rng(704401)
    donor = np.arange(len(rows))
    sort = np.argsort(strata,kind="stable")
    for g in np.split(sort,1+np.flatnonzero(np.diff(strata[sort]))):
        ix = rng.permutation(g)
        donor[ix] = np.roll(ix,1)
    features = [[],[]]
    start = np.r_[0,np.flatnonzero(np.diff(f))+1,len(f)]
    for a,b in zip(start[:-1],start[1:]):
        s = slice(a,b)
        base_x = design_bias(cat[s])
        v = values[s,:2].astype(float)
        base, _ = reconstruct(base_x,v,np.r_[1e-5,np.full(base_x.shape[1]-1,4.)])
        for j,z in enumerate((factors[s], factors[donor[s]])):
            arr = candidate_features(cat[s],z,v,base_x,base)
            if a == 0:
                changed = v.copy()
                changed[0] = [5.,4.]
                changed_base, _ = reconstruct(base_x,changed,np.r_[1e-5,np.full(base_x.shape[1]-1,4.)])
                test = candidate_features(cat[s],z,changed,base_x,changed_base)
                np.testing.assert_allclose(arr[0,:4],test[0,:4],atol=2e-6,rtol=0)
            features[j].append(arr)
    real, shuffled = map(np.vstack,features)
    assert np.isfinite(real).all() and np.isfinite(shuffled).all()
    tmp = WORK/"validation.partial.npz"
    np.savez(tmp, real=real, donor=shuffled, raw=values, coverage=np.log1p(count).astype(np.float32),
             feed=f,item=item,target=rows["target"].to_numpy())
    tmp.replace(WORK/"validation.npz")
    report = {}
    for w,name in enumerate(("fit","early","late")):
        mask = wave==w
        y = values[mask,:2].astype(float)
        denomin = np.square(y-real[mask,:2]).mean(0)
        report[name] = {"rows":int(mask.sum()),"feeds":len(np.unique(f[mask])),
                        "coverage_by_previous_id":float((count[mask]>0).mean()),
                        "placebo_same_item":float((item[donor[mask]]==item[mask]).mean()),
                        "r2_relative_to_other_items_category_mean":
                          {k:(1-np.square(y-x[mask,2:4]).mean(0)/denomin).tolist()
                           for k,x in (("real",real),("shuffled",shuffled))}}
    (HERE/"reconstruction.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)


if __name__ == "__main__":
    main()

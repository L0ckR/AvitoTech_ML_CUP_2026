"""Learn regularized cross-code regressions using genuine choices and own next actions."""
import json
import numpy as np
import lightgbm as lgb
from scipy import linalg, sparse
from scipy.special import softmax
from .data import HERE, WORK, SOURCES

WIDTH = 4096
KINDS = ("organic", "choice")
METHODS = ("full", "diagonal", "sham")


def load_source():
    tables = []
    for name in ("old", "new"):
        with np.load(SOURCES[name]) as source, np.load(WORK / (name+".npz")) as encoded:
            tables.append({k: source[k] for k in ("uid", "feed", "timestamp", "slot", "cat", "mask", "raw")})
            tables[-1].update({k: encoded[k] for k in ("history", "offers")})
    data = {k: np.concatenate([a[k] for a in tables]) for k in tables[0]}
    known = np.flatnonzero(data["uid"] > 0)
    ordered = known[np.lexsort((data["feed"][known], data["timestamp"][known], data["uid"][known]))]
    first = ordered[np.r_[True, np.diff(data["uid"][ordered]) != 0]]
    first = first[np.argsort(data["timestamp"][first], kind="stable")]
    return {k: v[first] for k, v in data.items()}


def profile(codes):
    n, width = codes.shape
    idx = codes.astype("i4")
    values = (idx >= 0) * np.exp(-np.arange(width, dtype="f4") / 16)
    idx[idx < 0] = 0
    mat = sparse.csr_matrix((values.flatten(), idx.flatten(), np.arange(n+1, dtype="i8")*width), shape=(n, WIDTH))
    mat.sum_duplicates()
    mat.eliminate_zeros()
    np.sqrt(mat.data, out=mat.data)
    norm = np.asarray(mat.multiply(mat).sum(axis=1)).ravel()**.5
    return sparse.diags(1/np.maximum(norm, 1e-6), dtype="f4") @ mat


def outcome(codes, weights):
    rr, cc = np.nonzero((codes >= 0) & (weights != 0))
    return sparse.coo_matrix((weights[rr, cc].astype("f4"), (rr, codes[rr, cc])), shape=(len(codes), WIDTH)).tocsr()


def stock_inputs(data, rows):
    slot = data["slot"][rows].astype("f4")
    cat = data["cat"][rows]
    codes = data["offers"][rows]
    return np.concatenate((data["raw"][rows].astype("f4"), np.stack((cat, codes//64, slot,
        slot/np.maximum(1, np.max(slot, axis=1, keepdims=True))), axis=-1)), axis=-1)


def stock(data, first, selected):
    # The first column of the sample is the chosen *label*. Sample column is never an input.
    mask = data["mask"][first]
    target = np.zeros(mask.shape, "i1")
    target[:, 0] = 1
    features = stock_inputs(data, first)[mask]
    train = lgb.Dataset(features, label=target[mask], categorical_feature=[5, 6])
    model = lgb.train(dict(objective="binary", num_threads=3, learning_rate=.09, num_leaves=31,
                           min_data_in_leaf=300, verbosity=-1, deterministic=True, force_col_wise=True), train, num_boost_round=80)
    probs = []
    for start in range(0, len(selected), 32000):
        idx = selected[start:start+32000]
        x = stock_inputs(data, idx)
        score = model.predict(x.reshape(-1,x.shape[-1]), raw_score=True, num_threads=3).reshape(x.shape[:2])
        probs.append(softmax(np.where(data["mask"][idx],score,-np.inf), axis=1).astype("f4"))
    return np.concatenate(probs)


def matched_permutation(history, timestamp):
    # Match on the newest available coarse interest, depth and source period.
    valid = history >= 0
    latest = history[np.arange(len(history)), valid.argmax(1)] // 64
    strata = np.column_stack((latest, valid.sum(1)//8, timestamp//(2*86400)))
    rng = np.random.default_rng(394621)
    ordered = np.lexsort((rng.random(len(strata)), *strata.T))
    bounds = np.r_[0, 1+np.flatnonzero(np.any(np.diff(strata[ordered],axis=0),axis=1)), len(strata)]
    perm = np.arange(len(history))
    for start, end in zip(bounds, bounds[1:]):
        group = ordered[start:end]
        perm[group] = np.roll(group, 1)
    return perm


def regress(history, target, popularity, ts):
    x = profile(history)
    perm = matched_permutation(history, ts)
    mean = np.asarray(x.sum(0)).ravel().astype("f8")/len(history)
    target_mean = np.asarray(target.sum(0)).ravel().astype("f8")/len(history)
    cross = (x.T @ target).toarray().astype("f8") - len(history)*np.outer(mean, target_mean)
    sham = (x[perm].T @ target).toarray().astype("f8") - len(history)*np.outer(mean, target_mean)
    gram = (x.T @ x).toarray().astype("f8") - len(history)*np.outer(mean, mean)
    diag = np.maximum(0, np.diag(gram))
    regularizer = .25 * diag + .15 * np.median(diag[diag > 0])
    gram.flat[::WIDTH+1] += regularizer
    diagonal = (cross/(diag+regularizer)[:, None]).astype("f4")
    lower = linalg.cho_factor(gram, lower=True, check_finite=False, overwrite_a=True)
    coef = {"full": linalg.cho_solve(lower,cross,check_finite=False).astype("f4"),
            "sham": linalg.cho_solve(lower,sham,check_finite=False).astype("f4"), "diagonal": diagonal}
    return dict(**coef, mean=mean.astype("f4"),
                frequency=((popularity+50)/(popularity.sum()+50*WIDTH)).astype("f4"))


def scores(model, hx, codes, rows):
    x = profile(hx)
    outputs = {}
    for method in METHODS:
        coef = model[method]
        bias = model["mean"] @ coef
        value = np.zeros(len(codes), "f4")
        for start in range(0, len(hx), 384):
            end = min(start+384, len(hx))
            lo, hi = np.searchsorted(rows, [start, end])
            loc = np.flatnonzero(codes[lo:hi] >= 0) + lo
            if len(loc):
                pred = x[start:end] @ coef
                c = codes[loc]
                value[loc] = np.arcsinh((pred[rows[loc]-start,c]-bias[c])/model["frequency"][c])
        outputs[method] = value
    return outputs


def main():
    d = load_source()
    ts = d["timestamp"]
    cut1, cut2 = np.quantile(ts,[.12,.83]).astype("i8")
    warm = np.flatnonzero(ts <= cut1)
    fit = np.flatnonzero((ts > cut1) & (ts <= cut2))
    hold = np.flatnonzero(ts > cut2)
    with np.load(SOURCES["val"]) as val:
        assert ts.max() < val["timestamp"].min() and not np.intersect1d(d["uid"],val["uid"][val["uid"]>0]).size
    probabilities = stock(d, warm, np.r_[fit,hold])
    source = dict(warm=len(warm),fit=len(fit),hold=len(hold),buyers=len(ts),cut1=int(cut1),cut2=int(cut2),tasks={})
    print("opportunity model ready", source, flush=True)
    for kind in KINDS:
        if kind == "organic":
            c = d["history"][fit,:4]
            mask = (c >= 0).astype("f4")
            mask /= np.maximum(1, mask.sum(1,keepdims=True))
            eligible = (mask.sum(1)>0) & (d["history"][fit,4:]>=0).any(1)
            r = fit[eligible]
            y = outcome(c[eligible],mask[eligible])
            popularity = np.asarray(y.sum(0)).ravel()
            hx = d["history"][r,4:]
        else:
            r = fit
            w = -probabilities[:len(fit)].copy()
            w[:,0] += 1
            c = d["offers"][r]
            y = outcome(c,w)
            popularity = np.bincount(c[c[:,0]>=0,0].astype(int), minlength=WIDTH)
            hx = d["history"][r]
        model = regress(hx,y,popularity,ts[r])
        np.savez(WORK / (kind+"-model.npz"),**model)
        # Holdout accuracy within the same fine-comparison opportunity for both tasks.
        h = hold[::4]
        c = d["offers"][h]
        s = scores(model,d["history"][h],c.ravel(),np.repeat(np.arange(len(h)),c.shape[1]))
        p = probabilities[len(fit):][::4]
        # The control fixes same category and coarse code, both positions are close,
        # and positive and negative have near-equal predicted opportunity/attractiveness.
        mask = d["mask"][h].copy();mask[:,0] = False
        mask &= (d["cat"][h] == d["cat"][h,:1]) & (c//64 == c[:,:1]//64) & (c >= 0) & (c != c[:,:1])
        mask &= (np.abs(d["slot"][h].astype("i4")-d["slot"][h,:1]) <= 7) & (abs(np.log(p.clip(1e-12))-np.log(p[:,:1].clip(1e-12))) <= .7)
        use = mask.any(1); r0=np.flatnonzero(use); comp=np.argmax(mask,axis=1)[r0]
        def accuracy(values):
            diff=values[r0,0]-values[r0,comp]
            return float(np.mean((diff>0)+.5*(diff==0)))
        source["tasks"][kind] = dict(training_buyers=len(r), holdout_close_pairs=len(r0),
            stock_accuracy=accuracy(p),accuracy={k:accuracy(v.reshape(c.shape)) for k,v in s.items()})
        with np.load(WORK/"val.npz") as encoded, np.load(SOURCES["val"]) as val:
            vr=np.repeat(np.arange(len(val["feed"])),np.diff(val["offset"]))
            np.savez(WORK/(kind+"-val.npz"),**scores(model,encoded["history"],encoded["offers"],vr))
        print(kind,source["tasks"][kind],flush=True)
    (HERE/"source.json").write_text(json.dumps(source,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()

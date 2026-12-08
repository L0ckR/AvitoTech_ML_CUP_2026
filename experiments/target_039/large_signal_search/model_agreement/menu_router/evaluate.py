"""Choose a complete ranking using the observed agreement between four ready rankers."""
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import polars as pl

from ..library import DATA, KEY, PUB, WORK
from ...target_guided_updates.evaluate import assess, official_scorer

HERE = Path(__file__).resolve().parent
STAGE = Path("/tmp/avito-supervised-item-identity/trajectory-choice")
STORE = Path("/tmp/avito-menu-router")
ARMS = ("public", "r02_source", "catboost", "hstu")
PERIODS = ("fit", "cal", "early", "late")
THRESHOLDS = (0, .002, .005, .01, .02, .04, .08, .16, float("inf"))
SALT = 730921


def checked_inputs(name):
    if name == "val":
        tab = pl.read_parquet(WORK / "val.parquet", columns=[*KEY, *ARMS])
    else:
        tab = pl.read_parquet(PUB).sort(KEY).rename({"score": "public"})
        for arm in ARMS[1:]:
            t = pl.read_parquet(WORK / f"{arm}-test.parquet").sort(KEY)
            assert t.select(KEY).equals(tab.select(KEY))
            tab = tab.with_columns(t[arm])
    f, i = (tab[k].to_numpy() for k in KEY)
    s = np.column_stack([tab[a].to_numpy() for a in ARMS])
    assert np.isfinite(s).all()
    def stage(n):
        return np.load(STAGE / name / f"{n}.npy", mmap_mode="r")
    assert np.array_equal(stage("feed"), f) and np.array_equal(stage("item"), i)
    off = np.r_[0, np.flatnonzero(np.diff(f)) + 1, len(f)]
    ctx = stage("ctx")[off[:-1]]
    np.testing.assert_array_equal(stage("feed_key")[ctx], f[off[:-1]])
    uid = stage("uid")[ctx].astype("i8")
    buyer = np.where(uid > 0, uid, -f[off[:-1]].astype("i8")-1)
    return f, i, s, off, stage, ctx, buyer


def history_features(stage, rows, length):
    """Gather only serving-time candidate states for top proposals."""
    cos = stage("cos")[rows, :32]
    match = stage("match")[rows, :32]
    present = np.arange(32) < length[:, None, None, None]
    valid = (cos != -128) & present
    q = cos.astype("f4") / 127
    def mean(a, mask):
        return np.sum(a * mask, axis=-1) / np.maximum(1, mask.sum(-1))
    def maxcos(start, stop):
        v = valid[..., start:stop]
        return np.where(v.any(-1), np.max(np.where(v, q[..., start:stop], -2), axis=-1), 0)
    return np.stack([np.where(valid[..., 0], q[..., 0], 0),
                     mean(q[..., :8], valid[..., :8]), maxcos(0, 8), maxcos(8, 32),
                     mean((match[..., :8] & 1) > 0, present[..., :8]),
                     mean((match[..., 8:32] & 1) > 0, present[..., 8:32]),
                     ((match & 2) > 0).any(-1), valid[..., :8].any(-1)], axis=-1)


def features(f, i, s, off, stage, ctx):
    n = np.diff(off)
    g = np.repeat(np.arange(len(n)), n)
    q = np.arange(len(f)) - off[g]
    top = np.minimum(np.arange(20), n[:, None] - 1)
    ranks = np.empty_like(s, dtype="i4")
    rows = []
    blocks = []
    normalized = np.empty_like(s, dtype="f8")
    for k in range(len(ARMS)):
        values = s[:, k].astype("f8")
        order = np.lexsort((i, -values, f))
        ranks[order, k] = q
        row = order[off[:-1, None] + top]
        rows.append(row)
        mean = np.add.reduceat(values, off[:-1]) / n
        centered = values - mean[g]
        sd = np.sqrt(np.add.reduceat(centered**2, off[:-1]) / n)
        normalized[:, k] = centered / np.maximum(sd[g], 1e-12)
        blocks.append(normalized[row[:,0],k,None] - normalized[row[:,[1,4,9]],k])
    top_rows = np.stack(rows, axis=1)
    for a,b in combinations(range(len(ARMS)), 2):
        ra = ranks[rows[a], b]
        for depth in (1,3,5,10,20):
            d = np.minimum(n, depth)
            valid = np.arange(depth) < d[:, None]
            blocks.append(((ra[:,:depth] < d[:,None]) & valid).sum(1) / d)
        sq = (ranks[:,a].astype("f8")-ranks[:,b])**2
        blocks.append(1 - 6*np.add.reduceat(sq, off[:-1]) / np.maximum(1,n.astype("f8")*(n.astype("f8")**2-1)))
        blocks.append(normalized[rows[a][:,0],a] - normalized[rows[b][:,0],a])
        blocks.append(normalized[rows[b][:,0],b] - normalized[rows[a][:,0],b])
    agreement_columns = np.column_stack(blocks).shape[1]
    hist = history_features(stage, top_rows[:,:,:5], stage("hlen")[ctx])
    weights = (1/np.log2(np.arange(5)+2)) * (np.arange(5) < n[:,None])
    weights /= weights.sum(1,keepdims=True)
    for h in (hist[:,:,0,:], np.einsum("nmkd,nk->nmd",hist,weights)):
        blocks.append((h[:,1:,:]-h[:,:1,:]).reshape(len(n),-1))
    x = np.column_stack(blocks)
    assert np.isfinite(x).all()
    return x, agreement_columns


def length_permutation(rows, n, buyer, salt):
    """Carry a whole vector across independent buyers within 32 adjacent length ranks."""
    rng = np.random.default_rng(salt)
    perm = np.array(rows)
    order = np.lexsort((rng.random(len(rows)), n[rows]))
    groups = np.array_split(order, max(1, int(np.ceil(len(rows)/32))))
    for group in groups:
        local = rng.permutation(group)
        for roll in rng.permutation(np.arange(1,len(local))):
            donors = np.roll(local, roll)
            if np.all(buyer[rows[donors]] != buyer[rows[local]]):
                perm[local] = rows[donors]
                break
        else:
            raise ValueError("No buyer-disjoint shift")
    return perm


def fit_model(x, target):
    mean, sd = x.mean(0), np.maximum(x.std(0), 1e-6)
    z = np.clip((x - mean) / sd, -4, 4)
    z0, y0 = z.mean(0), target.mean(0)
    z = z-z0
    alpha = np.linalg.solve(z.T @ z + .05*len(z)*np.eye(z.shape[1]), z.T @ (target-y0))
    return mean, sd, z0, y0, alpha


def predict(model, x):
    mean, sd, z0, y0, alpha = model
    return (np.clip((x-mean)/sd,-4,4)-z0) @ alpha + y0


def choices(pred, threshold):
    best = pred.argmax(1)
    return np.where(pred[np.arange(len(pred)),best] > threshold, best+1, 0)


def best_threshold(pred, gains):
    ii = np.arange(len(gains))
    grid = [float(gains[ii, choices(pred,t)].mean()) for t in THRESHOLDS]
    best = len(grid)-1-int(np.argmax(grid[::-1]))
    return THRESHOLDS[best], grid


def described(threshold):
    return threshold if np.isfinite(threshold) else "abstain"


def summary(arm, nd, top, static):
    r = np.arange(len(arm))
    v = nd[r, arm]
    base = nd[:,0]
    oracle = nd.max(1)
    delta = v - base
    return dict(feeds=len(r), ndcg=float(v.mean()), delta=float(delta.mean()),
                delta_to_static=float((v-nd[:,static]).mean()),
                oracle_share_vs_static=float((v-nd[:,static]).mean()/max(1e-12,(oracle-nd[:,static]).mean())),
                top1_helped=int((top[r,arm] > top[:,0]).sum()), top1_hurt=int((top[r,arm] < top[:,0]).sum()),
                helped=int((delta>1e-12).sum()), hurt=int((delta< -1e-12).sum()),
                actions=dict(zip(ARMS, np.bincount(arm,minlength=4).tolist())))


def main():
    STORE.mkdir(exist_ok=True)
    z = np.load(DATA)
    f, i, s, off, stage, ctx, buyer = checked_inputs("val")
    for a,b in ((f,z["f"]),(i,z["i"]),(s[:,0],z["b"]),(off,z["off"])):
        np.testing.assert_array_equal(a,b)
    x, n_agreement = features(f,i,s,off,stage,ctx)
    n = np.diff(off)
    rows = {k: np.flatnonzero(z[k]) for k in PERIODS}
    assert [len(v) for v in rows.values()]==[5006,2524,2069,4811]
    fit_rows = rows["fit"]
    buyer_sets = {k: set(buyer[r][buyer[r]>0].tolist()) for k,r in rows.items()}
    intersections = {a+"_"+b:len(buyer_sets[a]&buyer_sets[b]) for a,b in combinations(PERIODS,2)}
    assert not any(intersections[a+"_"+b] for a in ("fit","cal") for b in ("early","late"))
    assert intersections["fit_cal"] == 0
    labels = z["y"]
    results = [assess(s[:,k],f,i,labels) for k in range(4)]
    nd = np.column_stack([v["ndcg"] for v in results])
    top = np.column_stack([labels[v["top"]] for v in results])
    gains = nd-nd[:,0,None]
    assert np.allclose(nd[rows["early"],0].mean(), .3836177174603258, atol=1e-12,rtol=0)
    assert np.allclose(nd[rows["late"],0].mean(), .3829634213681394, atol=1e-12,rtol=0)
    static = int(nd[fit_rows].mean(0).argmax())
    curves = {}
    predictions = {a: np.full((len(n),3),np.nan) for a in ("real","shuffled_gain","shuffled_context")}
    # Known repeat buyers receive the same fold. Feed-specific anonymous keys are negative.
    fold = ((buyer.astype("uint64") * np.uint64(11400714819323198485)) >> np.uint64(32)) % 5
    all_held = np.concatenate([rows[k] for k in PERIODS[1:]])
    def train(trainrows, query, salt):
        donor = length_permutation(trainrows,n,buyer,SALT+salt)
        for arm, donor_rows in (("real",trainrows),("shuffled_gain",donor)):
            m = fit_model(x[trainrows],gains[donor_rows,1:])
            predictions[arm][query] = predict(m,x[query])
            if arm == "real" and salt == 0:
                np.savez(STORE/"model.npz",**dict(zip(("mean","sd","z0","y0","alpha"),m)))
        return donor
    donors=train(fit_rows,all_held,0)
    for k in range(5):
        fold_rows = fit_rows[fold[fit_rows]==k]
        train(fit_rows[fold[fit_rows]!=k],fold_rows,k+1)
        cp = length_permutation(fold_rows,n,buyer,SALT+10+k)
        predictions["shuffled_context"][fold_rows]=predictions["real"][cp]
    for k,name in enumerate(PERIODS[1:]):
        rr=rows[name]
        cp=length_permutation(rr,n,buyer,SALT+20+k)
        predictions["shuffled_context"][rr]=predictions["real"][cp]
    cuts={}
    for k,p in predictions.items():
        rr=rows["cal"]
        cuts[k],curves[k]=best_threshold(p[rr],gains[rr])
    report=dict(arms=ARMS,fit_count=len(fit_rows),independent_known_buyer_overlaps=intersections,
                anonymous_by_period={p:int((buyer[rr]<0).sum()) for p,rr in rows.items()},
                features=dict(agreement=n_agreement,history_difference=x.shape[1]-n_agreement),
                gain_shuffle_length_match=dict(exact=int((n[fit_rows]==n[donors]).sum()),
                    median=float(np.median(abs(n[fit_rows]-n[donors]))),
                    p95=float(np.percentile(abs(n[fit_rows]-n[donors]),95))),
                static_fit_choice=ARMS[static],thresholds={k:described(v) for k,v in cuts.items()},
                calibration_grid=[described(t) for t in THRESHOLDS],calibration_deltas=curves,periods={})
    judge = official_scorer()
    for k,rr in rows.items():
        block=dict(static_ndcg=dict(zip(ARMS,nd[rr].mean(0).tolist())),
                   oracle=summary(nd[rr].argmax(1),nd[rr],top[rr],static))
        for arm,p in predictions.items():
            for name,t in (("own",cuts[arm]),("real",cuts["real"])):
                if arm == "real" and name == "real": continue
                action=choices(p[rr],t)
                block[f"{arm}_{name}"]=summary(action,nd[rr],top[rr],static)
            block[arm+"_zero_threshold"]=summary(choices(p[rr],0),nd[rr],top[rr],static)
        report["periods"][k]=block
        if k in ("early","late"):
            action=choices(predictions["real"][rr],cuts["real"])
            mask=np.repeat(z[k],n)
            raw=s[mask][np.arange(mask.sum()),np.repeat(action,n[rr])]
            replay=judge(pl.DataFrame(dict(feed_id=f[mask],target=labels[mask],score=raw)))
            np.testing.assert_allclose(replay["ndcg"],block["real_own"]["ndcg"],rtol=0,atol=1e-12)
            assert replay["rows"]==len(raw) and replay["groups"]==len(rr)
            block["official_replay"]=replay["ndcg"]
    report["release"]=all(report["periods"][k]["real_own"]["delta"] > max(
        .0001,*(report["periods"][k][arm+"_"+t]["delta"] for arm in ("shuffled_gain","shuffled_context") for t in ("own","real")))
        for k in ("early","late"))
    (HERE/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report["thresholds"],report["gain_shuffle_length_match"])
    for k,p in report["periods"].items():
        print(k,p["static_ndcg"],[(n,p[n]["delta"]) for n in ("oracle","real_own","shuffled_gain_own","shuffled_context_own","real_zero_threshold")])
    if report["release"]:
        write_test(cuts["real"])


def write_test(cut):
    from evaluate import write_submission
    from ...exact_covisits.release.submit import choice
    z = np.load(STORE/"model.npz")
    model=[z[k] for k in ("mean","sd","z0","y0","alpha")]
    f,i,s,off,stage,ctx,_=checked_inputs("test")
    x,_=features(f,i,s,off,stage,ctx)
    a=choices(predict(model,x),cut)
    vals=s[np.arange(len(f)),np.repeat(a,np.diff(off))]
    dest=HERE/"submission-menu-router.parquet"
    write_submission(pl.DataFrame(dict(feed_id=f,item_id=i,score=vals)),choice.TEMPLATE,dest)
    out=pl.read_parquet(dest).sort(KEY)
    np.testing.assert_array_equal(out["score"].to_numpy(),vals)
    assert len(out)==2904806 and len(a)==28595
    print("verified",dest,hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__=="__main__":
    main()

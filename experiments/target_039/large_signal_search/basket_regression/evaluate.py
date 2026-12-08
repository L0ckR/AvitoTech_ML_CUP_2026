"""Check calibrated improvements on identical candidates and within broadly equivalent offerings."""
import json

import numpy as np
import polars as pl

from .data import HERE, WORK, SOURCES
from .fit import KINDS, METHODS
from ..choice_expert.evaluate import FIT_END, TUNE_END, BINS, components, official_scorer, ranked_metrics, transfer
from ..cross_category_audience.evaluate import combine
from ..exact_covisits.recent.release import apply, arrays, depths, HERE as COVISITS
from ..organic_choices.evaluate import baselines


def pairs(starts, lengths, y, base, coarse, full, item):
    left, right = [], []
    for start, size in zip(starts,lengths):
        indices = np.arange(start, start+size)
        nearest = None
        for pos in indices[y[indices]>0]:
            if full[pos]<0:
                continue
            possible = indices[(y[indices]==0) & (coarse[indices]==coarse[pos]) &
                               (full[indices]!=full[pos]) & (full[indices]>=0)]
            if len(possible):
                gap = np.abs(base[possible] - base[pos])
                j = np.lexsort((item[possible],gap))[0]
                key = (gap[j],item[pos],item[possible[j]],int(pos),int(possible[j]))
                if nearest is None or key < nearest:
                    nearest = key
        if nearest is not None and nearest[0]<=.15:
            left.append(nearest[-2]);right.append(nearest[-1])
    return np.asarray(left, dtype=int), np.asarray(right, dtype=int)


def inputs():
    data, fit, _, frozen, _ = baselines()
    f, i, y, t = [data[k].to_numpy() for k in ("feed_id","item_id","target","timestamp")]
    keys, old, recent = arrays("val")
    assert keys.cast(data.select("feed_id","item_id").schema).equals(data.select("feed_id","item_id"))
    with np.load(SOURCES["val"]) as val, np.load(WORK/"val.npz") as enc:
        assert np.array_equal(np.repeat(val["feed"], np.diff(val["offset"])), f)
        assert np.array_equal(val["item"], i) and np.array_equal(val["target"],y)
        code = enc["offers"]
        coarse = val["cat"].astype("i4")*64+code//64
    receipt = json.loads((COVISITS/"submission.json").read_text())
    base = apply(frozen["choice_release"], old, recent, f, receipt["calibration"])
    return f,i,y,t,fit,base,code,coarse,receipt


def main():
    f,i,y,t,fit,base,code,coarse,receipt = inputs()
    cols = {}
    for kind in KINDS:
        with np.load(WORK/(kind+"-val.npz")) as z:
            for method in METHODS:
                cols[kind+"_"+method]=z[method]
    arms = {m:[k+"_"+m for k in KINDS] for m in METHODS}
    arms.update({k:[k+"_full"] for k in KINDS})
    weights, scores = {}, {"base":base}
    for arm, names in arms.items():
        scores[arm], weights[arm] = combine(base.astype("f8"),[cols[name] for name in names],y,fit,f)
    judge = official_scorer()
    w_public = json.loads(BINS.read_text())["bins"]
    waves = {}
    for name, mask in (("early",(t>FIT_END)&(t<=TUNE_END)),("late",t>TUNE_END)):
        ff,ii,yy,b,c,g = f[mask],i[mask],y[mask],base[mask],code[mask],coarse[mask]
        starts,lens = components(ff)
        nd0,top0 = ranked_metrics(b,ff,ii,yy)
        np.testing.assert_allclose(nd0.mean(),receipt["waves"][name]["choice_release"]["all"]["ndcg"],rtol=0,atol=1e-12)
        rank0 = depths(b,ff,ii,yy)
        left,right = pairs(starts,lens,yy,b,g,c,ii)
        def acc(values):
            d=values[left]-values[right]
            return float(np.mean((d>0)+.5*(d==0)))
        metrics = {}
        for arm, allscores in scores.items():
            value = allscores[mask]
            nd,top=ranked_metrics(value,ff,ii,yy);diff=nd-nd0
            np.testing.assert_allclose(nd.mean(),judge(pl.DataFrame(dict(feed_id=ff,target=yy,score=value)))["ndcg"],rtol=0,atol=1e-12)
            rank=depths(value,ff,ii,yy)
            metrics[arm]=dict(ndcg=float(nd.mean()),delta=float(diff.mean()),public_lengths=transfer(diff,lens,w_public),
                first_fixed=int(((yy[top]>0)&(yy[top0]==0)).sum()),first_lost=int(((yy[top]==0)&(yy[top0]>0)).sum()),
                deep_to_top10=int(((yy>0)&(rank<=10)&(rank0>30)).sum()),top10_to_deep=int(((yy>0)&(rank>30)&(rank0<=10)).sum()),
                close_accuracy=acc(value))
        waves[name] = dict(feeds=len(lens),candidates=len(ff),coded=int((c>=0).sum()),close_pairs=len(left),
                           standalone_close_accuracy={k:acc(v[mask]) for k,v in cols.items()},metrics=metrics)
    result = dict(arms=arms, fit_feeds=int(len(np.unique(f[fit]))), weights=weights, waves=waves)
    (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print([(k,{a:v["delta"] for a,v in w["metrics"].items()}) for k,w in waves.items()],flush=True)


if __name__ == "__main__":
    main()

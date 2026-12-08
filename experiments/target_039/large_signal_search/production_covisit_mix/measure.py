"""Separate the quality of an additional score from changes in the reference ranker over time."""
import json
from pathlib import Path

import numpy as np
import polars as pl

from ..backbone_transfer_v2.oracle import permuted_groups
from ..basket_regression.data import WORK as BASKET
from ..choice_expert.evaluate import FIT_END, TUNE_END, components, centered, calibration, ranked_metrics, official_scorer
from ..choice_expert.release.second import WORK as CHOICE
from ..cross_category_audience.evaluate import combine
from ..exact_covisits.recent.release import HERE as COV, apply, arrays
from ..organic_choices.evaluate import baselines
from ...learner.fit import R02, SEEDS
from experiments.neural_fulltrain_20261117.compare import ordinal

HERE = Path(__file__).resolve().parent
NATIVE = [Path("/tmp/avito-observation-neural-039/validation.parquet"),
          Path("/tmp/avito-cross-seed-latents-039/seed42-keys.parquet")]


def aligned(reference, values, f, item):
    # Preserve the per-feed distribution of reference logits exactly.
    sorted_reference = reference[np.lexsort((item,reference,f))]
    output = np.empty(len(f),dtype=reference.dtype)
    output[np.lexsort((item,values,f))] = sorted_reference
    return output


def wave(pred, old, f, i, y, mask):
    a,top = ranked_metrics(pred[mask],f[mask],i[mask],y[mask])
    b,btop = ranked_metrics(old[mask],f[mask],i[mask],y[mask])
    zz = y[mask]
    off = official_scorer()(pl.DataFrame(dict(feed_id=f[mask],score=pred[mask].astype("f4"),target=zz)))
    np.testing.assert_allclose(a.mean(),off["ndcg"],atol=1e-12,rtol=0)
    return dict(feeds=len(a),base=float(b.mean()),ndcg=float(a.mean()),delta=float((a-b).mean()),
                first_fixed=int(((zz[top]>0)&(zz[btop]==0)).sum()),first_lost=int(((zz[top]==0)&(zz[btop]>0)).sum()))


def main():
    d,fit,anchor,archive,choice_receipt = baselines()
    keys = ["feed_id","item_id"]
    f,i,t,y,u = [d[k].to_numpy() for k in (*keys,"timestamp","target","user_id")]
    starts, sizes = components(f)
    def scores(path, col, frame):
        tab = pl.read_parquet(path,columns=keys+[col]).sort(keys)
        assert tab.select(keys).cast(frame.select(keys).schema).equals(frame.select(keys))
        return tab[col].to_numpy().astype(float)
    native = np.mean([scores(path,"raw",d) for path in NATIVE],axis=0)
    native = centered(native,starts,sizes)
    actual = t>FIT_END
    pure = anchor.copy(); held=d.filter(pl.Series(actual)); fh,ih=f[actual],i[actual]
    standard_ranks = np.mean([ordinal(fh,ih,scores(R02 / f"seed-{s}/validation_predictions.parquet","score",held)) for s in SEEDS],axis=0)
    pure[actual] = aligned(anchor[actual],standard_ranks,fh,ih)
    standardized_native = aligned(anchor,native,f,i)
    diff = standardized_native - anchor
    z,old,recent = arrays("val")
    assert z.cast(d.select(keys).schema).equals(d.select(keys))
    support = old | recent
    personal = scores(CHOICE/"validation-predictions-equal-42-666.parquet","direct",d)-scores(CHOICE/"validation-predictions-equal-42-666.parquet","intrinsic",d)
    req = json.loads((COV/"submission.json").read_text())
    current = apply(archive["choice_release"],old,recent,f,req["calibration"])
    shuffle = permuted_groups(support.astype("i4"),anchor,f,i,starts,sizes).astype(bool)
    fold_time = np.median(t[starts][fit[starts]])
    half2 = fit & (t>fold_time)
    half1 = fit & (t<=fold_time) & ~np.isin(u,np.unique(u[half2&(u>0)]))
    folds = {"all":fit,"first":half1,"second":half2}
    masks = {"early":(t>FIT_END)&(t<=TUNE_END),"late":t>TUNE_END}
    mixes = {}; passed=True
    for name,use in folds.items():
        if name == "all":
            baseline=current
        else:
            tmp,_=calibration(anchor,personal,y,f,use,starts,sizes)
            baseline,_=combine(tmp,[old,recent],y,use,f)
        cases={}
        for kind,extra in [("common",[diff]),("true",[diff,diff*support]),("sham",[diff,diff*shuffle])]:
            pred,w=combine(baseline.astype(float),extra,y,use,f)
            periods = dict(masks)
            if name=="first":periods["later_oof"]=half2
            cases[kind]=dict(weights=w,periods={label:wave(pred,baseline,f,i,y,m) for label,m in periods.items()})
        for period in masks:
            delta = cases["true"]["periods"][period]["delta"]
            passed &= delta>0
            if name=="all":
                passed &= all(delta>cases[other]["periods"][period]["delta"] for other in ("common","sham"))
                np.testing.assert_allclose(cases["true"]["periods"][period]["base"],req["waves"][period]["choice_release"]["all"]["ndcg"],atol=1e-12,rtol=0)
        mixes[name]=cases
    # For the diagnostic hold each pre-covisit score recipe and every calibration fixed
    # after the first half of OOF, then vary only the baseline between comparisons.
    signals = []
    for kind in ["organic","choice"]:
        with np.load(BASKET/(kind+"-val.npz")) as src:signals.append(src["full"])
    audit = {}
    for tag,seed in [("constant_production",native),("plain_adapted",pure),("deployed_segments",anchor)]:
        p,_=calibration(seed,personal,y,f,half1,starts,sizes)
        both,_=combine(p,[old,recent],y,half1,f)
        basket,_=combine(both,signals,y,half1,f)
        audit[tag]={n:dict(covisits=wave(both,p,f,i,y,m),basket=wave(basket,both,f,i,y,m))
                    for n,m in {"later_oof":half2,**masks}.items()}
    result=dict(fold_feeds={k:np.unique(f[m]).size for k,m in folds.items()},mix=mixes,transfer=audit,release_gate=bool(passed))
    (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("eligible",passed,{k:{n:v["delta"] for n,v in arm["periods"].items()} for k,arm in mixes["all"].items()},flush=True)


if __name__=="__main__":
    main()

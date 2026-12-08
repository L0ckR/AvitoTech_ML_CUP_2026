"""Compare true recipient residuals to reassigned historical recipients on complete lists."""
import argparse
import json

import numpy as np
import polars as pl

from ...sequential_transducer.context_readout.fit import make_baseline
from ...supervised_item_identity.trajectory_choice.intent_filter.fit import target_fit
from ...target_guided_updates.evaluate import FIT_END, TUNE_END, assess, compare, components, official_scorer
from .stage import HERE, WORK


def run(name, relative_to):
    data, base, fit, _ = make_baseline()
    f,i,y,t,cal = (data[k] for k in ("f","i","y","t","prior"))
    keys = pl.DataFrame({"feed_id": f, "item_id": i})
    def load(stem):
        frame = pl.read_parquet(WORK / (stem+"-logits.parquet"))
        assert frame.select(keys.columns).cast(keys.schema).equals(keys)
        return {col: frame[col].to_numpy().astype("f8") for col in ("own","matched","sham")}
    logits = load(name)
    if relative_to:
        source = load(relative_to)
        logits = {k:v-source[k] for k,v in logits.items()}
    inputs = {arm:logits["own"] - logits[arm] for arm in ("matched","sham")}
    inputs["market_from_menu"] = logits["matched"] - logits["sham"]
    waves = {"calibration":cal, "early":(t>FIT_END)&(t<=TUNE_END), "late":t>TUNE_END}
    judge = official_scorer()
    def rates(score, m):
        return assess(score[m], f[m], i[m], y[m], judge)
    reference = {k:rates(base,m) for k,m in waves.items()}
    def evaluate(v):
        return {k:rates(v,m) for k,m in waves.items()}
    def comparison(values, baseline):
        result = {}
        for k,m in waves.items():
            d = compare(values[k],baseline[k],y[m])
            d["ndcg"] = float(values[k]["ndcg"].mean())
            dif = values[k]["ndcg"]-baseline[k]["ndcg"]
            d["oracle_use_only_on_helped_feeds"] = float(np.maximum(dif,0).mean())
            result[k] = d
        return result
    weights, measured = {}, {}
    for arm,x in inputs.items():
        coefficient = target_fit(x[fit,None],base[fit].astype("f8"),y[fit],f[fit])[0]
        weights[arm] = float(coefficient)
        measured[arm] = evaluate((base.astype("f8") + x*coefficient).astype("f4"))
    sham_same_weight = evaluate((base.astype("f8") + inputs["sham"]*weights["matched"]).astype("f4"))
    direct = {k:comparison(v,reference) for k,v in measured.items()}
    selected = {k: v if direct[k]["calibration"]["delta"] > 0 else reference for k,v in measured.items()}
    output = dict(fit_feeds=len(components(f[fit])[0]), weight=weights,
                  direct=direct, gated={k:comparison(v,reference) for k,v in selected.items()},
                  matched_vs_sham=comparison(measured["matched"],measured["sham"]),
                  matched_vs_sham_same_weight=comparison(measured["matched"],sham_same_weight),
                  baseline={k:float(v["ndcg"].mean()) for k,v in reference.items()})
    if not relative_to:
        own = evaluate(logits["own"])
        output["raw_model"] = {k:comparison(evaluate(v),own) for k,v in logits.items()}
    if name == "real" and relative_to:
        contrasts = {}
        for other in ("ordinary","shuffled"):
            control = load(other)
            change = (control["own"]-source["own"]) - (control["matched"]-source["matched"])
            independent = float(target_fit(change[fit,None],base[fit].astype("f8"),y[fit],f[fit])[0])
            contrasts[other] = {}
            for label, w in (("matched_weight",weights["matched"]),("own_weight",independent)):
                res = evaluate((base.astype("f8")+w*change).astype("f4"))
                contrasts[other][label] = {"weight":w, "real_minus_control":comparison(measured["matched"],res)}
        output["training_contrasts"] = contrasts
    tag = name + ("-minus-"+relative_to if relative_to else "")
    (HERE / (tag+"-results.json")).write_text(json.dumps(output,indent=2)+"\n")
    print("weights",weights, {arm:{k:z["delta"] for k,z in v.items()} for arm,v in direct.items()},flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--name",default="production")
    parser.add_argument("--relative-to")
    args=parser.parse_args()
    run(args.name,args.relative_to)

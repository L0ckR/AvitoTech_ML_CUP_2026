"""Replace the archived ensemble's existing FDX fine-tune branch with the catalog fine-tune."""
import json

import numpy as np

from ..dec04_ensemble.mixer import HOST, layout, transformed
from ..dec04_readout.ridge import score, zscore
from ..dec04_stack import scores
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot import blend
from .catalog import OUT


def forecasts(stage):
    split = "test" if stage=="test" else "val"
    _, off, n, g = layout(split)
    suf = f"{stage}-val.npy" if stage!="test" else "test.npy"
    finetune = f"{stage}-val.npy" if stage!="test" else "oof-test.npy"
    old = np.load(HOST/"dec04_adaptation/full-warm"/finetune)
    new = np.load(OUT/finetune)
    # The original stack assigns exactly 30% to the fine-tuned FDX's normal rank quantile.
    change = .30*(transformed(new,off,n,g)[1]-transformed(old,off,n,g)[1])
    mix = np.load(HOST/"dec04_ensemble/historical"/suf)
    directory = HOST/"dec05_gradient/e125"
    name = "align-full-test" if stage=="test" else "align-val"
    grad = zscore(np.load(directory/f"{name}.npy"),n)
    original = np.load(directory/f"historical-{stage}.npy")
    np.testing.assert_allclose(.925*zscore(mix,n)+.075*grad,original,atol=2e-6,rtol=0.)
    best = np.load(HOST/f"dec05_archived_adapters/{stage}.npy")
    output = {"original":best}
    for label, amount in [("half", .5), ("full", 1.)]:
        updated = .925*zscore(mix+amount*change,n)+.075*grad
        # The outer graph ensemble puts 95% on the preceding gradient blend, after standardization.
        output[label] = best + .95*(zscore(updated,n)-zscore(original,n))
    return output


def main():
    v,g,lab,_,keys,masks,clean = split_data()
    n,y,u,f = v["M"].to_numpy(),lab["target"].to_numpy(),v["user_id"].to_numpy(),v["feed_id"].to_numpy()
    rec = dict(replacement="replace half or all of the existing 30% catalog-free FDX branch before applying the existing score transforms")
    for stage, scope in [("temporal",masks["late"]), ("oof",masks["all"])]:
        x=forecasts(stage)
        per = {k:score(n,y,s)[scope] for k,s in x.items()}
        info={}
        for k,s in x.items():
            obs,sig = scores.official_report(lab,s,v,g,{"held":scope})
            np.testing.assert_allclose(obs["held"],per[k].mean(),atol=1e-10,rtol=0)
            info[k]=dict(ndcg=obs["held"],vs_original=blend.pair(per[k],per["original"],u[scope],f[scope]))
        if stage=="temporal":
            early = {k:float(score(n,y,s)[clean].mean()) for k,s in x.items()}
            rec["early"]=early
            rec["chosen"]=max(early,key=early.get)
        rec[stage]=info
    expected = json.loads((HOST/"dec05_archived_adapters/results.json").read_text())
    for stage in ("oof","temporal"):
        np.testing.assert_allclose(rec[stage]["original"]["ndcg"],expected["metrics"][stage]["raw"]["ndcg"],atol=1e-10,rtol=0.)
    rec["organizer"]=sig
    if rec["chosen"]!="original":
        chosen = forecasts("test")[rec["chosen"]]
        rec["submission"] = blend.serialize_submission(OUT/"branch-replacement.parquet",chosen,keys,blend.TEMPLATE)
    (OUT/"branch-replacement.json").write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n")
    print(rec, flush=True)


if __name__=="__main__":
    main()

"""Evaluate an owner's pre-show numeric utility conditional on the same offer set."""
import json

import numpy as np
import polars as pl
import torch

from .stage import CACHE, ROOT, HERE, CUT, SEED, parts, read_context, load
from .fit import NumericTaste, tensor, draw_donors
from ...sequential_transducer.context_readout.fit import make_baseline
from ...supervised_item_identity.trajectory_choice.intent_filter.fit import target_fit
from ...target_guided_updates.evaluate import assess, compare, digest, FIT_END, TUNE_END, official_scorer, per_feed_ndcg


def load_model(name, context_width):
    model = NumericTaste(context_width, name=="personal")
    model.load_state_dict(torch.load(CACHE/(name+".pt"),map_location="cpu",weights_only=True))
    return model.eval()


@torch.inference_mode()
def export(split):
    nt = int((load(CACHE,"time")<CUT).sum())
    bank = {k:load(CACHE,k)[:nt] for k in ("uid","cell","user")}
    models = {key:load_model(key,load(CACHE,"context").shape[1]) for key in ("personal","menu")}
    chunks = []
    for part in parts(split):
        folder=ROOT/split/f"{part:03d}"
        ctx,cell=read_context(folder)
        ctx=tensor(ctx)
        user=load(folder,"user")
        uid=load(folder,"uid")
        donors=draw_donors(bank,cell,uid,SEED+397+part,9)
        pers=models["personal"]
        own=pers.weights(ctx,tensor(user)/16)
        ref=torch.stack([pers.weights(ctx,tensor(bank["user"][ids])/16) for ids in donors.T])
        # Eight independent donors reproduce the same menu baseline used for the single held-out donor.
        reference=ref[:-1].mean(0)
        coeff=torch.stack([own-reference,ref[-1]-reference,models["menu"].weights(ctx,tensor(user)/16)],dim=1)
        size=load(folder,"size")
        raw=load(folder,"x")
        rank=load(folder,"rank2").astype("f4")/(2*np.repeat(size,size)[:,None])
        basis=pers.basis(tensor(np.column_stack([raw,rank])))
        feed_rows=torch.from_numpy(np.repeat(np.arange(len(size)),size))
        scores=(coeff[feed_rows]*basis[:,None,:]).sum(-1).numpy()
        frame={"feed_id":np.repeat(load(folder,"feed"),size),"item_id":load(folder,"iid"),"target":load(folder,"target")}
        frame.update(dict(zip(("personal","sham","menu"),scores.T,strict=True)))
        chunks.append(pl.DataFrame(frame))
    return pl.concat(chunks).sort("feed_id","item_id")


def evaluation():
    torch.set_num_threads(2)
    data,base,old,_=make_baseline()
    feed,item,y,t,cal=(data[k] for k in ("f","i","y","t","prior"))
    df=export("val")
    for k,a in zip(("feed_id","item_id","target"),(feed,item,y),strict=True):
        np.testing.assert_array_equal(df[k],a)
    waves={"early":(t>FIT_END)&(t<=TUNE_END),"late":t>TUNE_END}
    judge=official_scorer()
    before={w:assess(base[m],feed[m],item[m],y[m],judge) for w,m in waves.items()}
    result=dict(baseline={w:a["summary"]["ndcg"] for w,a in before.items()},
                data_sha={s:digest(CACHE/(s+".npy")) for s in ("uid","label","feed")},
                model_sha={s:digest(CACHE/(s+".pt")) for s in ("personal","menu")})
    for name,cols in [("personal",["personal"]),("menu",["menu"]),("menu_and_personal",["menu","personal"]),("sham",["sham"])]:
        delta=df.select(cols).to_numpy().astype("f8")
        weights=target_fit(delta[old],base[old].astype("f8"),y[old],feed[old])
        residual=delta@weights
        def apply(v,scale):
            return (base.astype("f8")+v*scale).astype("f4")
        doses=[0.,.25,.5,1.]
        cal_scores=[float(per_feed_ndcg(feed[cal],y[cal],apply(residual,s)[cal])[1].mean()) for s in doses]
        dose=doses[int(np.argmax(cal_scores))]
        variants=dict(selected=apply(residual,dose),full_dose=apply(residual,1))
        if "personal" in cols:
            other=df.select(["sham" if c=="personal" else c for c in cols]).to_numpy()@weights
            variants["matched_sham"]=apply(other,dose)
            variants["full_dose_sham"]=apply(other,1.)
        results={}
        for arm,pred in variants.items():
            results[arm]={}
            for name_wave,m in waves.items():
                current=assess(pred[m],feed[m],item[m],y[m],judge)
                results[arm][name_wave]={"ndcg":current["summary"]["ndcg"],**compare(current,before[name_wave],y[m])}
        result[name]=dict(columns=cols, beta=weights.tolist(),doses=doses,calibration=cal_scores,selected_dose=dose,waves=results)
        print(name,dose,[results["selected"][w]["delta"] for w in waves],flush=True)
    (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    evaluation()

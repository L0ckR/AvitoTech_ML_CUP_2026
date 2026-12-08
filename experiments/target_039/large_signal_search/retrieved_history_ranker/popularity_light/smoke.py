"""Check real batch views, identical common initialization, and independent paired training updates."""
from copy import copy
import json

import numpy as np
import torch

from . import arm, exposure
from .. import evaluate as ev, train
from ..collab_input import pair
from ..v9_stream import data, learn


def main():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    args=arm.opts("cpu",2)
    torch.manual_seed(args.seed)
    control=data.source_model()
    torch.manual_seed(args.seed)
    light=arm.new_model()
    for model in (control,light): learn.cpu_heads(model,"cpu")
    changed=("c_mlp.0.weight","wide.weight","f_mean","f_std")
    for k,v in control.state_dict().items():
        if k not in changed:
            torch.testing.assert_close(v,light.state_dict()[k],rtol=0,atol=0)
    objects=(control,light)
    raw,ds=data.prepare("train",264,train.vectors("train"),"cpu")
    count=exposure.read("train",264)
    alt=arm.view(copy(ds),count)
    lib,_,_,names=data.sources()
    base=lib.N_DENSE+2
    eligible=np.flatnonzero(~np.isin(raw.uid,pair.excluded_buyers()))
    ids=np.sort(np.random.default_rng(4941).choice(eligible,256,replace=False))
    hold=np.sort(np.random.default_rng(4942).choice(np.setdiff1d(eligible,ids),128,replace=False))
    original=ds.gather(ids[:8]); altered=alt.gather(ids[:8]); keep=original["cmask"]
    original_x=control.dense(original); altered_x=light.dense(altered)
    torch.testing.assert_close(original_x[..., :base],altered_x[..., :base],rtol=0,atol=0)
    torch.testing.assert_close(original_x[...,base+8:base+28],altered_x[...,base+1:],rtol=0,atol=0)
    native_rows=altered["ci"][keep].numpy()
    np.testing.assert_array_equal(altered_x[...,base][keep].numpy(),np.log1p(count[native_rows].astype("f4")).astype("f2").astype("f4"))
    if light.cfg["xt_names"]!=[arm.EXPOSURE,*names.FEED_CONTEXT_INPUTS] or light.cfg["xt_rel"]:
        raise ValueError("Incompatible treatment view")
    weights={};losses={};stage_batches=ds.batches(ids,shuffle=True,rng=np.random.default_rng(99))
    for label,model,view in zip(("full","light"),objects,(ds,alt),strict=True):
        model.eval()
        learn.statistics(model,view,ids,args)
        groups=[dict(params=[p for name,p in model.named_parameters() if (p.ndim>=2 and "emb" not in name)==dec],weight_decay=.02 if dec else 0.) for dec in (True,False)]
        opt=torch.optim.AdamW(groups,lr=.001,betas=(.9,.98))
        model.train(); acc=0.0
        torch.manual_seed(777*23)
        before=model.head[0].weight.detach().clone() if hasattr(model.head,"__getitem__") else model.wide.weight.detach().clone()
        for j,feeds in enumerate(stage_batches):
            _,loss=learn.update(model,opt,view,feeds,j,139360,args,lib)
            acc+=loss
        after=model.head[0].weight.detach() if hasattr(model.head,"__getitem__") else model.wide.weight.detach()
        if torch.equal(before,after):
            raise ValueError("The model did not train")
        losses[label]=acc/len(ids)
        with torch.inference_mode():
            model.eval()
            pieces=[]
            for feeds in ds.batches(hold,shuffle=False):
                for physical in data.microbatches(view,feeds,args.micro_slots,args.micro_feeds):
                    b=view.gather(physical)
                    y=b.pop("y"); mask=b["cmask"]
                    with torch.autocast("cpu",dtype=torch.bfloat16):
                        x=model(b)
                    widths=mask.sum(1).numpy()
                    native=b["ci"][mask].numpy()
                    pieces.append(np.column_stack((np.repeat(raw.feed[physical],widths),raw.iid[native],
                                                  y[mask].numpy(),x[mask].float().numpy())))
            vals=np.concatenate(pieces)
            s=np.lexsort((vals[:,1],vals[:,0]))
            f,i,y,x=vals[s].T
            weights[label]=ev.assess(x,f.astype("i4"),i.astype("i4"),y.astype("i4"),ev.official_scorer())["summary"]["ndcg"]
    out=dict(part=264,eligible_feeds=len(eligible),train=256,disjoint_held=128,updates=len(stage_batches),
             paired_training_data_sha=learn.digest(ids),held_sha=learn.digest(hold),common_initial_weights_exact=True,
             context_and_base_dense_features_exact=True,raw_exposure_storage_roundtrip=True,
             raw_exposure_checked=len(native_rows),treatment_dense_inputs=altered_x.shape[-1],control_dense_inputs=original_x.shape[-1],
             train_loss=losses,within_train_technical_hold_ndcg=weights,author_inputs_checked=arm.EXPOSURE,
             train_usage="technical 256 samples; large paired training runs separately on complete source shards")
    ev.write_report(arm.HERE/"smoke.json",out)
    print(json.dumps(out),flush=True)


if __name__=="__main__":
    main()

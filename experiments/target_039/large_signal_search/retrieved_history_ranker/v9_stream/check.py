"""Replay one original optimizer update per pilot shard from the saved pilot state."""
import argparse
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from . import learn
from .data import sources,source_model,prepare
from .. import train,evaluate as ev
from ..train_collab.probe_data import original
from ..performance_audit.muon_replay import compare


def restore(state):
    model=source_model()
    model.load_state_dict(state["model"])
    learn.cpu_heads(model,"cpu")
    groups=[{"params":[p for n,p in model.named_parameters() if (p.ndim>=2 and "emb" not in n)==decay]}
            for decay in (True,False)]
    opt=torch.optim.AdamW(groups)
    opt.load_state_dict(deepcopy(state["optimizer"]))
    return model.train(),opt


def run(name):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    lib,*_=sources()
    root=learn.ROOT/name
    state=torch.load(root/"resume.pt",map_location="cpu",weights_only=True)
    snapshot=torch.load(root/f'{state["index"]}.pt',map_location="cpu",weights_only=True)
    if not compare(state["model"],snapshot["model"]) or state["index"]!=2:
        raise ValueError("A completed two-shard CPU proof is required")
    out=[]
    for rec in state["records"]:
        s,ds=prepare("train",rec["part"],train.vectors("train"),"cpu")
        ids=np.flatnonzero((s.size>=32)&(s.size<=64)&(s.hlen>=64))[:4]
        b=ds.gather(ids,with_pos=True)
        actual=ds.xt[:,:8].numpy()
        expected=np.log1p(original("train",rec["part"])).astype("f2")
        if not np.array_equal(actual,expected):
            raise ValueError("Native collaborative columns are not aligned")
        mask=b["cmask"]
        indices=b["ci"][mask].numpy()
        np.testing.assert_array_equal(b["y"][mask].numpy(),s.target[indices])
        np.testing.assert_array_equal(b["pos"][mask].numpy(),s.pos[indices])
        np.testing.assert_array_equal(b["ccat"][mask].numpy(),s.cat[indices])
        m1,o1=restore(state)
        m2,o2=restore(state)
        recipe=state["recipe"]
        total=recipe["updates_per_epoch"]*recipe["epochs"]
        args=SimpleNamespace(device="cpu",micro_slots=32768,micro_feeds=512)
        torch.manual_seed(1127)
        _,first=learn.update(m1,o1,ds,ids,state["step"],total,args,lib)
        torch.manual_seed(1127)
        for pg in o2.param_groups:pg["lr"]=learn.lr_at(state["step"],total)
        x=m2.dense(b)
        with torch.autocast("cpu",dtype=torch.bfloat16):
            score=m2(b,x,use_pos=True)
        main=lib.listwise_loss(score,b["y"],mask,norm="feed",denom=512)
        target=(-b["pos"].float()/10.).masked_fill(~mask,-1e4).softmax(1)*mask
        logp=m2.aux_out.masked_fill(~mask,-1e4).log_softmax(1)
        p=1.-b["dom"][:,1]
        loss=main+.5*(-(target*logp).sum(1)*p).sum()/p.sum().clamp_min(1e-6)
        o2.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m2.parameters(),1.)
        o2.step()
        match_model=compare(m1.state_dict(),m2.state_dict())
        match_opt=compare(o1.state_dict(),o2.state_dict())
        if not (match_model and match_opt and first==float(main.detach()*512)):
            raise ValueError("Published one-batch update equations and streaming update differ")
        out.append(dict(part=rec["part"],native_feeds=s.feed[ids].tolist(),candidates=len(indices),
                        all_collab_values_checked=actual.size,updated_model_bitwise_equal=match_model,
                        updated_adamw_bitwise_equal=match_opt,click_loss_sum=first))
        del ds,s
    sh,tst=prepare("test",0,train.vectors("test"),"cpu")
    test_ids=np.flatnonzero(sh.size>=32)[:3]
    q=tst.gather(test_ids)
    assert "y" not in q and "pos" not in q
    m1.load_state_dict(state["model"])
    with torch.no_grad(),torch.autocast("cpu",dtype=torch.bfloat16):
        scores=m1.eval()(q)[q["cmask"]].float().numpy()
    items=sh.iid[q["ci"][q["cmask"]].numpy()]
    native=pl.DataFrame(dict(feed_id=np.repeat(sh.feed[test_ids],sh.size[test_ids]),item_id=items,score=scores))
    sample=pl.read_parquet(ev.TEMPLATE,columns=ev.KEY).filter(pl.col("feed_id").is_in(sh.feed[test_ids].tolist()))
    ordered=sample.join(native,on=ev.KEY,how="left",validate="1:1",maintain_order="left")
    if (len(native)!=len(sample) or not np.isfinite(ordered["score"].to_numpy()).all()
                 or not ordered.select(ev.KEY).equals(sample)):
        raise ValueError("Real test rows differ from the official template")
    result=dict(snapshot_sha=ev.sha(root/"2.pt"),resume_sha=ev.sha(root/"resume.pt"),train_updates=state["step"],
                windows=out,test_smoke=dict(feeds=len(test_ids),rows=len(native),label_free=True,
                                            all_keys_in_sample_order=True))
    ev.write_report(learn.HERE/"pilot-replay.json",result)
    print(result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name",default="v9-cpu-two23")
    run(p.parse_args().name)

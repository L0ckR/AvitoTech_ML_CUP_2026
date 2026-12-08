"""Adapt one frozen starting checkpoint on matched new versus previously trained-on buyers."""
import gc
import json

import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds
from avito_ranker.model import Ranker
from avito_ranker.model.config import RankerConfig
from avito_ranker.model.inputs import InputView
from avito_ranker.paths import recipe_dir
from avito_ranker.training.train import TrainingRecipe

from ..dec04_bounded_features.covis_inputs import attach
from ..dec04_native.train import DIST_EDGES, MAX_FEEDS, POS_EDGES, SIZE_EDGES, nuisance, source_loss
from ..dec04_readout.ridge import digest as file_hash, score, zscore
from ..dec04_stack import scores
from ..dec05_e125_packed.train import store
from ..dec05_history_choice.evaluate import RICH
from ..dec05_native_ft.run import score as forecast
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_views.evaluate import ANCHOR,SOURCE
from ..dec05_teacher_gate.student import export_predictions,memory_batch
from ..fdx_pilot import blend
from ..fdx_pilot.large_subset import compact_subset
from .panel import NATIVE,OUT,SEED,digest

ARMS=("old","new")


def train(cfg,bare,initial,device,area,arms,*,initial_path=None):
    control, candidate = arms
    with np.load(area/"paired.npz") as p:
        panels={a:p[a] for a in (*arms,"calibration")}
    receipt=json.loads((area/"panel.json").read_text())
    if any(digest(ids)!=receipt["sha"][a] for a,ids in panels.items()):
        raise ValueError("Source panels have changed")
    allids=np.union1d(panels[control],panels[candidate])
    count=len(panels[control])
    if count!=receipt["pairs"] or len(panels[candidate])!=count or len(allids)!=2*count or np.isin(panels["calibration"],allids).any():
        raise ValueError("Overlapping arm or exposure rows")
    with np.load(NATIVE/"panel-context-gaps.npz") as p:
        roster,prob=p["roster"],p["prob"]
    table=read_feeds("train")
    cal=panels["calibration"]
    position,_=nuisance(table,dict(roster=cal,prob=prob[np.searchsorted(roster,cal)]),np.arange(len(cal)))
    position=torch.from_numpy(position).to(device)
    user,feed=(table[k].to_numpy()[allids] for k in ("user_id","feed_id"))
    fold=torch.as_tensor(np.where(user>0,user,-1-feed.astype("i8"))%2,device=device)
    data=compact_subset(table,allids,bare,"cpu",256,scattered=True)
    attach("train",data,bare,allids)
    if data.view!=cfg.view or data.domain_mix is not None:
        raise ValueError("Unexpected student inputs")
    net=Ranker(cfg).to(device)
    net.load_state_dict(initial)
    with torch.inference_mode():
        soft=torch.from_numpy(forecast(net.eval(),data)).to(device)
    probability=prob[np.searchsorted(roster,allids)]
    data.set_domain_mix(probability)
    p=torch.from_numpy(probability).to(device)
    edges=[torch.tensor(x,device=device) for x in (SIZE_EDGES,POS_EDGES,DIST_EDGES)]
    recipe=TrainingRecipe.read(recipe_dir()/"student_wide.toml")
    index={a:np.searchsorted(allids,panels[a]) for a in arms}
    sizes=data.feed_sizes[index[control]]
    np.testing.assert_array_equal(sizes,data.feed_sizes[index[candidate]])
    groups=np.argsort(sizes,kind="stable").reshape(-1,256)
    rng=np.random.default_rng(SEED)
    groups=np.stack([r[rng.permutation(len(r))] for r in groups]).reshape(-1,32)
    groups=groups[rng.permutation(len(groups))]
    meta={"panels":receipt["sha"],"start":file_hash(initial_path or SOURCE/"selected.pt"),"seed":SEED,"batch":32,
          "steps":len(groups),"max_lr":.00005,"position_calibration":len(cal),
          "loss":"half real clicks with fixed train-only position correction, half initial random-domain student logits; auxiliary order"}
    (area/"protocol.json").write_text(json.dumps(meta,indent=2)+"\n")
    for arm in arms:
        final=area/f"{arm}.pt"
        if final.exists():
            continue
        net.load_state_dict(initial)
        net.train()
        optimizer=torch.optim.AdamW(net.parameters(),lr=5e-5,weight_decay=.01)
        resume=area/f"{arm}-resume.pt"
        start=0
        if resume.exists():
            state=torch.load(resume,weights_only=True,map_location="cpu",mmap=True)
            if state["meta"]!=meta:raise ValueError("Different training protocol")
            net.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            start=state["step"]
        for i in range(start,len(groups)):
            ids=index[arm][groups[i]]
            optimizer.zero_grad(set_to_none=True)
            optimizer.param_groups[0]["lr"]=5e-5*min(1.,(i+1)/25)*(.25+.75*(1+np.cos(np.pi*i/len(groups)))/2)
            torch.manual_seed(SEED+17000+i)
            small_batches=4 if initial_path is not None and data.feed_sizes[ids].max()<=105 else 8
            for sub in np.array_split(ids,small_batches):
                b=memory_batch(data.gather(sub,with_positions=True),device)
                hard,order=source_loss(net,b,p,recipe,position,fold,edges,soft,return_terms=True)
                order_weight=float((1-probability[sub]).sum()/max(1e-8,(1-probability[ids]).sum()))
                (hard*(MAX_FEEDS/32)+order*order_weight).backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            if i%64==0 and not torch.isfinite(norm).item():raise ValueError("Nonfinite update")
            optimizer.step()
            if (i+1)%128==0:
                store(resume,dict(meta=meta,step=i+1,model=net.state_dict(),optimizer=optimizer.state_dict()))
                print(arm,i+1,len(groups),flush=True)
        store(final,net.state_dict())


def report(area,arms):
    control, candidate = arms
    v,g,labels,t,kt,masks,_=split_data()
    u,f,y=v["user_id"].to_numpy(),v["feed_id"].to_numpy(),labels["target"].to_numpy()
    result={"scope":json.loads((area/"panel.json").read_text()),"fixed_share":.125}
    for mode in ("oof","temporal","test"):
        split="test" if mode=="test" else "val"
        n=(t if mode=="test" else v)["M"].to_numpy()
        vals={a:np.load(area/f"{a}-{split}.npy") for a in arms}
        parent=zscore(np.load(SOURCE/f"early-{split}.npy"),n)
        base=.875*zscore(np.load(ANCHOR/f"{mode}.npy"),n)+.125*zscore(parent,n)
        vals.update(source=parent,base=base)
        # Replace the incumbent student contribution with the prespecified candidate arm.
        vals["fixed"]=base+.125*(zscore(vals[candidate],n)-zscore(parent,n))
        if mode=="test":
            result["submission"]=blend.serialize_submission(area/"submission.parquet",vals["fixed"],kt,blend.TEMPLATE)
            break
        mask=masks["all" if mode=="oof" else "late"]
        per={k:score(n,y,a)[mask] for k,a in vals.items()}
        met={}
        for k,a in vals.items():
            obs,sig=scores.official_report(labels,a,v,g,{"held":mask})
            np.testing.assert_allclose(obs["held"],per[k].mean(),atol=2e-10,rtol=0)
            met[k]=obs["held"]
        for a,b in ((candidate,control),(candidate,"source"),("fixed","base")):
            met[a+"_minus_"+b]=blend.pair(per[a],per[b],u[mask],f[mask])
        result[mode],result["organizer"]=met,sig
    (area/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result["oof"],result["temporal"],flush=True)


def main(area=OUT,arms=ARMS):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    device=torch.device("cuda")
    _,total=torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(1.7*1024**3/total)
    cfg=RankerConfig.from_dict(torch.load(RICH/"exam-adapted/source.pt",map_location="cpu",mmap=True,weights_only=True)["config"])
    bare=InputView(tuple(c for c in cfg.view.columns if c.file.startswith("ctx_")))
    initial=torch.load(SOURCE/"selected.pt",map_location="cpu",weights_only=True,mmap=True)
    if not all((area/f"{a}.pt").is_file() for a in arms):
        train(cfg,bare,initial,device,area,arms)
    gc.collect()
    torch.cuda.empty_cache()
    export_predictions(cfg,bare,device,area,arms)
    report(area,arms)


if __name__=="__main__":
    main()

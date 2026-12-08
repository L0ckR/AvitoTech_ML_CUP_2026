"""Export candidate tokens and both prediction heads under two fixed ranking domains."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from avito_ranker.data.loader import load_split
from avito_ranker.model import Checkpoint, build_ranker
from avito_ranker.model.config import RankerConfig

SRC=Path(".cache/target040/fdx-pilot-all")
OUT=Path("/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec04_readout")


@torch.inference_mode()
def encode(name,split,device,limit,*,data=None,output=OUT,save_logits=False):
    state=torch.load(SRC/f"{name}.pt",weights_only=True,map_location="cpu")
    cp=Checkpoint(RankerConfig.from_dict(state["config"]),state["model"])
    model=build_ranker(cp).to(device).eval()
    if data is None:
        data=load_split(split,cp.config.view,device,state["max_history"])
    elif data.view != cp.config.view:
        raise ValueError("The token exporter received a different FDX input view")
    bld=[]
    # Project onto a fixed basis. No validation labels or batches enter this projection.
    rng=np.random.default_rng(120417)
    q=np.linalg.qr(rng.normal(size=(cp.config.d_model,56)))[0].astype("f4")
    q=torch.from_numpy(q).to(device)
    def capture(module,args):
        bld.append(args[0]@q)
    handle=model.head.register_forward_pre_hook(capture)
    n=len(data.feed_sizes) if not limit else min(limit,len(data.feed_sizes))
    feeds=np.arange(n)
    rows=int(data.feed_sizes[:n].sum())
    filename=f"{name}-{split}" + (f"-sample{n}" if limit else "")
    temp=output/(filename+".temp.npy")
    x=np.lib.format.open_memmap(temp,mode="w+",dtype="f2",shape=(rows,116))
    logits=np.empty(rows,"f4") if save_logits else None
    started=time.monotonic()
    for i,ids in enumerate(data.plan_batches(feeds,4096,64)):
        b=data.gather(ids)
        dense=model.dense_features(b)
        mask=b.candidate_mask
        ids_out=b.candidate_row[mask].cpu().numpy()
        features=[]
        for domain in (1,0):
            model.inference_domain=domain
            with torch.autocast(device.type,dtype=torch.bfloat16):
                score,position=model(b,dense,with_position_scores=True)
            if logits is not None and domain==1:
                logits[ids_out]=score[mask].float().cpu().numpy()
            features.extend((score[mask][:,None],position[mask][:,None],bld.pop()[mask]))
        x[ids_out]=torch.cat(features,dim=1).float().cpu().numpy()
        if i%100==0: print(filename,"batch",i,flush=True)
    del x
    temp.replace(output/(filename+".npy"))
    if logits is not None:
        np.save(output/(filename+"-logits.npy"),logits)
    handle.remove()
    print(filename,rows,time.monotonic()-started,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--member",default="fdx")
    p.add_argument("--device",default="cpu");p.add_argument("--threads",type=int,default=3)
    p.add_argument("--limit",type=int,default=0);p.add_argument("splits",nargs="+",choices=("val","test"))
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    OUT.mkdir(exist_ok=True,parents=True)
    for s in a.splits:
        encode(a.member,s,torch.device(a.device),a.limit)

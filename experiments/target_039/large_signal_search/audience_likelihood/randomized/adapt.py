"""Target-domain listwise adaptation of a buyer–listing interaction network."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..transfer.model import Model,query_data,tensor,WORK as PRETRAIN
from ...sequential_transducer.context_readout.fit import make_baseline
from ...target_guided_updates.evaluate import FIT_END,TUNE_END,assess,compare,components,official_scorer,per_feed_ndcg

HERE=Path(__file__).resolve().parent
WORK=Path("/tmp/avito-audience-target-adaptation")
SEED=28731
EPOCHS=(1,2,4)


def data():
    d,b,old,_=make_baseline()
    f,i,y,t,prior=(d[k] for k in ("f","i","y","t","prior"))
    start,size=components(f)
    z,h,pc=query_data("val")
    np.testing.assert_array_equal(z["feed"],f);np.testing.assert_array_equal(z["item"],i)
    np.testing.assert_array_equal(z["feed_key"],f[start])
    raw=tensor(np.column_stack([z["cvec"],pc]),"cuda")
    return dict(f=f,i=i,y=y,t=t,b=b,fit=old,cal=prior,sizes=size,start=start,
                h=tensor(h.copy(),"cuda"),v=raw,label=tensor(y.astype("f4"),"cuda"),
                stored=tensor(b.astype("f4"),"cuda"))


class Ranker(nn.Module):
    def __init__(self,pre,history):
        super().__init__()
        self.net=Model()
        if pre!="init":
            self.net.load_state_dict(torch.load(PRETRAIN/(pre+".pt"),weights_only=True,map_location="cpu")["model"])
        self.net.cuda()
        with torch.no_grad():
            mean=self.net.buyer(history[history.any(dim=1)]).mean(0)
        self.register_buffer("mean",mean)
        self.head=nn.Parameter(torch.zeros(48,device=history.device))

    def forward(self,h,v):
        buyer=self.net.buyer(h)-self.mean
        item=self.net.listing(v.flatten(0,1)).view(len(v),v.shape[1],-1)
        active=h.any(1)[:,None]&v.any(2)
        return ((buyer[:,None,:]*item)@(8*self.head)).masked_fill(~active,0)


def pack(d,index):
    n=d["sizes"][index]
    p=np.arange(n.max())[None,:]
    mask=p<n[:,None]
    rows=d["start"][index,None]+p
    rows[~mask]=0
    loc=tensor(rows,"cuda")
    return d["h"][tensor(index,"cuda")],d["v"][loc],d["stored"][loc],d["label"][loc],tensor(mask,"cuda")


def objective(delta,b,y,mask):
    safe_b=b.masked_fill(~mask,-1e6)
    logp=F.log_softmax(safe_b+delta,dim=1)
    num=y.masked_fill(~mask,0).sum(1)
    disc=1/torch.log2(torch.arange(2,b.shape[1]+2,device=b.device,dtype=b.dtype))
    idcg=disc.cumsum(0)[(num.long()-1).clamp(min=0)]
    # Negative feed gradient differs by its empirical gain mass. This prevents
    # heavily positive lists from being silently treated as one chosen item.
    target=.75*y.masked_fill(~mask,0)+.25*num[:,None]*safe_b.softmax(1)
    ce=-(target*logp).sum(1)/idcg
    per=mask.sum(1)
    diff=(delta-(delta*mask).sum(1)[:,None]/per[:,None]).masked_fill(~mask,0)
    return ce.mean()+.05*(diff.square().sum(1)/per).mean()


@torch.inference_mode()
def infer(net,d,feeds):
    ans=np.full(len(d["f"]),np.nan,"f4")
    sort=feeds[np.argsort(d["sizes"][feeds],kind="stable")]
    for j in range(0,len(sort),64):
        take=sort[j:j+64]
        h,v,b,_,mask=pack(d,take)
        raw=(b+net(h,v))[mask].cpu().numpy()
        ids=np.concatenate([np.arange(d["start"][ix],d["start"][ix]+d["sizes"][ix]) for ix in take])
        ans[ids]=raw
    return ans


def train(arm,d):
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    old=np.flatnonzero(d["fit"][d["start"]]);cal=np.flatnonzero(d["cal"][d["start"]])
    assert len(old)==5006 and len(cal)==2524
    net=Ranker(arm,d["h"][tensor(old,"cuda")])
    opt=torch.optim.AdamW([dict(params=net.net.parameters(),lr=1e-4),dict(params=[net.head],lr=.003)],weight_decay=.01)
    # Before target labels the model is exactly the submitted ensemble on the
    # external folds and its cross-calibrated counterpart on earlier folds.
    with torch.no_grad():
        h,v,_,_,_=pack(d,old[:12]);assert torch.count_nonzero(net(h,v)).item()==0
    mc=d["cal"]
    scores=[float(per_feed_ndcg(d["f"][mc],d["y"][mc],d["b"][mc])[1].mean())]
    for ep in range(1,max(EPOCHS)+1):
        net.train()
        for batch in np.array_split(rng.permutation(old),int(np.ceil(len(old)/32))):
            h,v,b,y,mask=pack(d,batch)
            loss=objective(net(h,v),b,y,mask)
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        if ep in EPOCHS:
            torch.save(net.state_dict(),WORK/f"{arm}-{ep}.pt")
            net.eval()
            val=infer(net,d,cal)
            nd=float(per_feed_ndcg(d["f"][mc],d["y"][mc],val[mc])[1].mean())
            scores.append(nd)
            print(arm,ep,nd,flush=True)
    winner=(0,*EPOCHS)[int(np.argmax(scores))]
    return dict(epoch=int(winner),calibration=scores)


def main():
    WORK.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.28)
    torch.backends.cuda.matmul.allow_tf32=False
    d=data()
    arms=("real","owner_sham","init")
    selection={arm:train(arm,d) for arm in arms}
    (HERE/"selection.json").write_text(json.dumps(selection,indent=2)+"\n")
    val=np.flatnonzero(d["t"][d["start"]]>FIT_END)
    outputs={"submitted":d["b"]}
    common=selection["real"]["epoch"] or 1
    for arm in arms:
        net=Ranker(arm,d["h"][tensor(np.flatnonzero(d["fit"][d["start"]]),"cuda")]).eval()
        for mode,epoch in (("selected",selection[arm]["epoch"]),("common",common),("first",1)):
            if epoch:
                net.load_state_dict(torch.load(WORK/f"{arm}-{epoch}.pt",weights_only=True))
                pred=infer(net,d,val)
            else:pred=d["b"]
            outputs[arm+"_"+mode]=pred
    judge=official_scorer()
    report={}
    for name,m in (("early",(d["t"]>FIT_END)&(d["t"]<=TUNE_END)),("late",d["t"]>TUNE_END)):
        f,i,y=d["f"][m],d["i"][m],d["y"][m]
        scores={k:assess(v[m],f,i,y,judge) for k,v in outputs.items()}
        results={}
        pairs=[(k,"submitted") for k in scores if k!="submitted"]
        for tag in ("selected","common"):
            pairs.extend([("real_"+tag,other+"_"+tag) for other in ("owner_sham","init")])
        for k,ref in pairs:
            z=compare(scores[k],scores[ref],y);z["ndcg"]=float(scores[k]["ndcg"].mean());results[k+"_vs_"+ref]=z
        report[name]=results
    (HERE/"results.json").write_text(json.dumps(dict(selection=selection,waves=report),indent=2)+"\n")
    print("selected",selection,{k:v["real_selected_vs_submitted"]["delta"] for k,v in report.items()},flush=True)


if __name__=="__main__":main()

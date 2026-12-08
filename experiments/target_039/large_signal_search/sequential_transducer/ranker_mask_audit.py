"""CPU, two-block checks using the actual pilot input and output functions."""

import hashlib
import json
from pathlib import Path

import torch

from .model import Ranker, inputs

HERE=Path(__file__).resolve().parent


def batch():
    torch.manual_seed(42118)
    b,n,h=3,7,9
    iv=lambda b,n: torch.randint(1,60,(b,n),dtype=torch.long)
    return {"idx":iv(b,n),"hidx":iv(b,h),"cat":iv(b,n),"hcat":iv(b,h),
            "htype":torch.randint(0,12,(b,h)),"hsource":torch.randint(0,25,(b,h)),
            "user":torch.randint(-100,100,(b,128),dtype=torch.int8),"x":torch.rand(b,n,5),
            "rank":torch.rand(b,n,5),"pad":torch.arange(n)[None,:]>=torch.tensor([7,4,3])[:,None],
            "hpad":torch.arange(h)[None,:]>=torch.tensor([9,6,0])[:,None],
            "pos":iv(b,n),"target":torch.randint(0,2,(b,n))},torch.randint(-110,110,(64,128),dtype=torch.int8)


def changed(raw):
    return {k:v.clone() for k,v in raw.items()}


def error(a,b):
    return float((a-b).abs().max())


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    raw,bank=batch()
    out={}
    run=lambda net,table:net(inputs(table,bank),auxiliary=True)
    for mode in ("hstu","softmax"):
        torch.manual_seed(6371)
        net=Ranker(mode).eval()
        with torch.autocast("cpu",dtype=torch.bfloat16):
            d=inputs(raw,bank)
            assert torch.equal(d["hidx"],raw["hidx"].flip((1,))) and torch.equal(d["valid"],~raw["hpad"].flip((1,)))
            logits,(past,future)=net(d,auxiliary=True)
            before_age_two=d["valid"][:,:-1] & (torch.arange(past.shape[1])<d["valid"].shape[1]-2)
            rr=changed(raw);rr["user"]=rr["user"].flip((1,));lx,(u,_)=run(net,rr)
            z={"buyer_embedding_into_historical_query":error(past,u),
               "buyer_embedding_into_valid_score_positive_control":error(lx[~raw["pad"]],logits[~raw["pad"]])}
            rr=changed(raw)
            for k in ("hidx","hcat","htype","hsource"): rr[k][:,:2]=1
            _,(u,_)=run(net,rr)
            z["newer_two_events_into_older_query"]=error(past[before_age_two],u[before_age_two])
            rr=changed(raw);rr["cat"][raw["pad"]]=62;rr["idx"][raw["pad"]]=61
            rr["x"][raw["pad"]]=30;rr["rank"][raw["pad"]]=60
            for k in ("hidx","hcat","htype","hsource"): rr[k][raw["hpad"]]=11
            lx,(u,_)=run(net,rr)
            z["all_raw_padding_into_valid_scores"]=error(logits[~raw["pad"]],lx[~raw["pad"]])
            z["all_raw_padding_into_valid_aux_queries"]=error(past[d["valid"][:,:-1]],u[d["valid"][:,:-1]])
            rr=changed(raw);perm=torch.randperm(raw["pad"].shape[1])
            for k in ("cat","idx","x","rank","pad","target","pos"): rr[k]=rr[k][:,perm]
            lx,(u,_)=run(net,rr)
            z["candidate_permutation_score_error"]=error(logits[:,perm][~rr["pad"]],lx[~rr["pad"]])
            z["candidate_permutation_into_history_query"]=error(past,u)
            rr=changed(raw);rr["target"]=1-rr["target"];rr["pos"]=rr["pos"].flip((1,))
            lx,_=run(net,rr)
            z["raw_labels_and_pos_into_inference_score"]=error(logits,lx)
            sibling=changed(d)
            sibling["candidate"][:,1:]*=-1
            sibling["numeric"][:,1:]+=5
            sibling["ccat"][:,1:]=10
            lx,(u,_)=net(sibling,auxiliary=True)
            z["other_candidate_tokens_into_first_at_fixed_slate_features"]=error(logits[:,0],lx[:,0])
            z["other_candidate_tokens_into_aux_queries"]=error(past,u)
        assert z["buyer_embedding_into_valid_score_positive_control"]>1e-5
        assert all(v==0 for k,v in z.items() if k!="buyer_embedding_into_valid_score_positive_control"),z
        out[mode]=z
    out["dtype"]="CPU bfloat16 autocast; inference mode, initialized weights, two real blocks"
    out["model_sha256"]=hashlib.sha256((HERE/"model.py").read_bytes()).hexdigest()
    (HERE/"ranker-mask-audit.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out,flush=True)


if __name__=="__main__": main()

"""CPU parity and perturbation checks for the actual pilot attention operator."""

import hashlib
import importlib.util
import json
from pathlib import Path

import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
REFERENCE=Path("/tmp/avito-reference-pt-hstu-attention.py")
COMMIT="dfe2515ea3093892de3fe03afa23b477e19fbb5e"
SHA256="dbee9893561de3e8a4b781a9323b48e39bc4a4aa4c97fb92c71a4e5ad69509d6"
BASE="https://github.com/meta-recsys/generative-recommenders/blob/"+COMMIT+"/generative_recommenders/ops/pytorch/pt_hstu_attention.py"
SCALE=1/128


def source():
    sha=hashlib.sha256(REFERENCE.read_bytes()).hexdigest()
    assert sha==SHA256
    spec=importlib.util.spec_from_file_location("meta_hstu_attention_reference",REFERENCE)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def register_layout():
    # The official math and official target mask run unchanged. Only the two
    # storage conversions are implemented locally on CPU if FBGEMM is absent.
    has=hasattr(torch.ops.fbgemm,"jagged_to_padded_dense") and hasattr(torch.ops.fbgemm,"dense_to_jagged")
    if has: return None
    lib=torch.library.Library("fbgemm","FRAGMENT")
    def to_padded(values,offsets,max_lengths,padding_value=0.):
        chunks=[values[a:b] for a,b in zip(offsets[0][:-1],offsets[0][1:])]
        return torch.stack([F.pad(x,(0,0,0,max_lengths[0]-len(x)),value=padding_value) for x in chunks])
    def to_jagged(dense,offsets,total_L=None):
        counts=offsets[0].diff().tolist()
        concatenated=torch.cat([row[:n] for row,n in zip(dense,counts)])
        assert total_L is None or len(concatenated)==total_L
        return concatenated,offsets
    lib.define("jagged_to_padded_dense(Tensor values, Tensor[] offsets, int[] max_lengths, float padding_value=0.) -> Tensor")
    lib.define("dense_to_jagged(Tensor dense, Tensor[] offsets, int? total_L=None) -> (Tensor, Tensor[])")
    lib.impl("jagged_to_padded_dense",to_padded,"CompositeImplicitAutograd")
    lib.impl("dense_to_jagged",to_jagged,"CompositeImplicitAutograd")
    return lib


def fixture():
    torch.manual_seed(87718)
    hist=torch.tensor([[1,1,1,1,1],[0,0,1,1,1],[0,0,0,0,1],[0,0,1,1,1]],dtype=torch.bool)
    cand=torch.tensor([[1,1,1,1],[1,1,0,0],[1,0,0,0],[1,1,1,0]],dtype=torch.bool)
    valid=torch.cat((hist,cand),1)
    tensors=[torch.randn(4,3,9,8,requires_grad=True) for _ in range(3)]
    beta=torch.randn(4,3,9,8)
    return hist,cand,valid,tensors,beta


def native_reference(ref,args,hist,cand,valid):
    def pack(z): return z.transpose(1,2)[valid]
    ts=[pack(x) for x in args]
    sizes=valid.sum(1)
    offsets=F.pad(torch.cumsum(sizes,0),(1,0))
    z=ref.pytorch_hstu_mha(max_seq_len=int(sizes.max()),alpha=args[0].shape[-1]**-.5,
            q=ts[0],k=ts[1],v=ts[2],seq_offsets=offsets,causal=True,num_targets=cand.sum(1),
            attn_scale=torch.tensor(SCALE),training=False)
    return z


def soft_reference(args,hist,cand,valid):
    q,k,v=[x.transpose(1,2) for x in args]
    z=[];h=hist.shape[1]
    for user,mask in enumerate(valid):
        for at in torch.nonzero(mask).ravel():
            prev=torch.nonzero(hist[user]).ravel()
            allowed=prev[prev<=at] if at<h else torch.cat([prev,at[None]])
            logits=torch.einsum("hd,thd->ht",q[user,at],k[user,allowed])*q.shape[-1]**-.5
            z.append(torch.einsum("ht,thd->hd",logits.softmax(dim=1),v[user,allowed]))
    return torch.stack(z)


def maxdiff(a,b):
    return float((a-b).abs().max().detach())


def perturbed(op,args,hist,cand,mode):
    # Alter one input at a time. Assess only legal output rows, as in the real scorer.
    base=op(*args,hist,mode).detach()
    hs=hist.shape[1]; valid=torch.cat((hist,cand),1); rho={}
    def perturb_allowed(name,inputs,outputs):
        new=[x.detach().clone() for x in args]
        for x in new: x.transpose(1,2)[inputs]+=7.
        alt=op(*new,hist,mode).detach()
        rho[name]=maxdiff(alt.transpose(1,2)[outputs],base.transpose(1,2)[outputs])
    rows=torch.arange(valid.shape[1])[None,:]
    perturb_allowed("later_history_into_earlier",valid&(rows>=3)&(rows<hs),valid&(rows<3))
    perturb_allowed("final_buyer_embedding_into_older_history",valid&(rows==hs-1),valid&(rows<hs-1))
    perturb_allowed("candidate_into_any_history",valid&(rows>=hs),valid&(rows<hs))
    perturb_allowed("sibling_candidate_into_first",valid&(rows>hs),valid&(rows==hs))
    perturb_allowed("padded_history_into_valid",~valid&(rows<hs),valid)
    perturb_allowed("padded_candidate_into_valid",~valid&(rows>=hs),valid)
    perturb_allowed("own_candidate_positive_control",valid&(rows==hs),valid&(rows==hs))
    assert all(v<2e-6 for k,v in rho.items() if "positive_control" not in k)
    assert rho["own_candidate_positive_control"]>1e-4
    return rho


def main():
    torch.set_num_threads(2)
    from .model import isolated_attention
    lib=register_layout()
    ref=source()
    hist,cand,valid,args,beta=fixture()
    out={"reference_url":BASE,"upstream_sha256":SHA256,
         "layout_operations":"local CPU jagged/pad conversion" if lib else "installed FBGEMM",
         "scale":SCALE,"histories":hist.sum(1).tolist(),"candidates":cand.sum(1).tolist(),"arms":{}}
    for mode in ("hstu","softmax"):
        padded_output=isolated_attention(*args,hist,mode).transpose(1,2)
        padded_history=padded_output[:,:hist.shape[1]][~hist]
        assert torch.isfinite(padded_output).all() and torch.count_nonzero(padded_history)==0
        actual=padded_output[valid]
        expected=(native_reference(ref,args,hist,cand,valid) if mode=="hstu" else soft_reference(args,hist,cand,valid))
        hist_rows=torch.nonzero(valid)[:,1]<hist.shape[1]
        w=beta.transpose(1,2)[valid]
        g1=torch.autograd.grad((actual*w).sum(),args)
        g2=torch.autograd.grad((expected*w).sum(),args)
        diff={"padded_history_max_abs":float(padded_history.abs().max().detach()),"history_forward":maxdiff(actual[hist_rows],expected[hist_rows]),
              "candidate_forward":maxdiff(actual[~hist_rows],expected[~hist_rows]),
              "qkv_backward":[maxdiff(a,b) for a,b in zip(g1,g2)],
              "perturbations":perturbed(isolated_attention,args,hist,cand,mode)}
        assert max(diff["history_forward"],diff["candidate_forward"],*diff["qkv_backward"])<3e-6
        out["arms"][mode]=diff
    (HERE/"attention-audit.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out),flush=True)


if __name__=="__main__": main()

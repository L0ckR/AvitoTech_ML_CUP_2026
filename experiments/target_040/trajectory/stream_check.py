"""Compare resident and host-streamed input, next-item logits, loss and gradients on the same real histories."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from avito_ranker.data import flatten
from neural_prepare import write_json

from . import causal_encoder as encoder


def run(args):
    root = args.root
    rng = np.random.default_rng(19609)
    off = encoder.array(root,"seq_off")
    chosen = np.sort(rng.choice(len(off)-1, 24, replace=False))
    lengths = np.diff(off)[chosen]
    rows = np.concatenate([np.arange(off[j],off[j+1]) for j in chosen])
    item, et, es, opens, new = [encoder.array(root,k)[rows] for k in ("tok_item","tok_et","tok_es","tgt_fe_multi","tgt_new")]
    # Include real corpus items outside the selected histories for the negative pool.
    keys = np.unique(np.r_[item, rng.integers(len(encoder.array(root,"keys")),size=1024)])
    def remap(values):
        return np.where(values<0,-1,np.searchsorted(keys,values)).astype("i4")
    off = np.r_[0,lengths.cumsum()]
    item, opens, new = [remap(v) for v in (item,opens,new)]
    bos = encoder.upstream._start_targets(off,item,et,es)
    slots = np.where(encoder.array(root,"item_count")[keys]>=3,np.arange(len(keys))+1,0).astype("i4")
    emb, cat = [encoder.array(root,n)[keys] for n in ("emb_idx","item_cat")]
    bank = flatten.read_item_embeddings("train")
    device = args.device
    torch.manual_seed(66031)
    model = encoder.upstream.build_model(len(keys),dict(d=48,layers=1,heads=4,dropout=.05),encoder.VARIANT).to(device)
    observations = []
    for host in (False,True):
        tensor_device = "cpu" if host else device
        def tensor(v):
            return torch.tensor(v,device=tensor_device)
        corpus = SimpleNamespace(off=tensor(off),lens=tensor(lengths),item=tensor(item),et=tensor(et),es=tensor(es),
                                 feed_opens=tensor(opens),tgt={"new":tensor(new)},
                                 start_tgt={k:tensor(v) for k,v in zip(encoder.upstream.HEADS,bos,strict=True)})
        items = encoder.LocalItems(bank,emb,cat,slots,device,host_content=host)
        items.corpus_items = torch.arange(len(keys),device=device,dtype=torch.int32)
        items.count_fe, items.count_new = [encoder.array(root,n)[keys] for n in ("count_fe","count_new")]
        items.set_sampling_correction(*encoder.NEG.values())
        items.logq = items.logq.to(device)
        model.zero_grad(set_to_none=True)
        torch.manual_seed(89317)
        batch, sequences, idx, mask, depth = encoder.trajectory_batch(corpus,np.arange(len(chosen)),device,host)
        with torch.autocast(device,dtype=torch.bfloat16):
            rep = items.rep(model,batch.item[idx],valid=mask,id_drop=.3)
            states = model.encode(rep,batch.et[idx].long()*mask,batch.es[idx].long()*mask)
        fe, positive = encoder.upstream._head_targets("fe",batch,idx,mask,sequences,states,depth,1536)
        novelties = batch.tgt["new"][idx][mask & (batch.tgt["new"][idx]>=0)]
        pool = encoder.upstream._negative_pool(positive,novelties,items,encoder.NEG)
        other, candidates = encoder.upstream._head_targets("new",batch,idx,mask,sequences,states,depth,1536)
        loss = states.sum()*0
        for head,x,y,weight in (("fe",fe,positive,1.),("new",other,candidates,.5)):
            query = model.query(x.float(),head)
            with torch.autocast(device,dtype=torch.bfloat16):
                value,_ = encoder.upstream.sampled_softmax(model,items,query,y,pool,model.logit_scale.exp().clamp(max=100.),.3)
            loss = loss+weight*value
        loss.backward()
        values = [rep,states,positive,candidates,pool,loss]
        for parameter in model.parameters():
            if parameter.grad is not None:
                g = parameter.grad
                if g.is_sparse:
                    g=g.coalesce()
                    values.extend([g.indices(),g.values()])
                else:
                    values.append(g)
        observations.append([v.detach().cpu().clone() for v in values])
    for left,right in zip(*observations,strict=True):
        torch.testing.assert_close(left,right,atol=0,rtol=0)
    result = dict(device=device,histories=len(chosen),events=int(lengths.sum()),items=len(keys),
                  tensors_checked=len(observations[0]),loss=float(observations[0][5]),exact_gradient_and_output_equality=True)
    write_json(Path(__file__).with_name("stream-check-"+device+".json"),result)
    print(result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=encoder.ROOT)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    args=p.parse_args()
    torch.set_num_threads(2)
    run(args)

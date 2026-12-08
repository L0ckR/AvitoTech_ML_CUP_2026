"""Compare compact moment storage with native SparseAdam on duplicate and previously unseen IDs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from .encoder_memory import CompactSparseAdam, MappedSparseAdam


def check(tmp,widths=(8,1),n=285_771):
    gen=torch.Generator().manual_seed(513)
    initial=[torch.randn(n,d,generator=gen) for d in widths]
    draws=[torch.randint(0,n,(1801,),generator=gen) for _ in range(5)]
    sizes={}
    saved={}
    for name,cls in (("native",MappedSparseAdam),("compact",CompactSparseAdam)):
        folder=tmp/name
        folder.mkdir(parents=True)
        params=[torch.nn.Parameter(v.clone()) for v in initial]
        optimizer=cls(params,lr=.001,folder=folder)
        grng=torch.Generator().manual_seed(97)
        for step,ids in enumerate(draws):
            ids=torch.cat((ids,ids[::4],draws[0][:300]))
            optimizer.param_groups[0]["lr"]=.01/(1+step)
            for k,p in enumerate(params):
                rows = ids[:0] if step==1 and k==1 else ids
                values=torch.randn(len(rows),widths[k],generator=grng)
                p.grad=None if step==3 and k==0 else torch.sparse_coo_tensor(rows[None],values,p.shape)
            optimizer.step()
        active=[torch.unique(torch.cat([v for i,v in enumerate(draws) if not (i==3 and k==0) and not (i==1 and k==1)]))
                for k in range(len(params))]
        for k,(p,rows) in enumerate(zip(params,active,strict=True)):
            state=optimizer.state[p]
            store=optimizer.stored_rows(p,rows) if name=="compact" else rows
            actual=dict(param=p.detach().clone(),m=state["exp_avg"].index_select(0,store),
                        v=state["exp_avg_sq"].index_select(0,store),step=state["step"])
            if name=="native":
                saved[k]=actual
            else:
                for field in ("param","m","v"):
                    torch.testing.assert_close(actual[field],saved[k][field],rtol=0,atol=0)
                assert actual["step"]==saved[k]["step"]
        sizes[name]=sum(f.stat().st_blocks*512 for f in folder.iterdir())
    assert sizes["compact"]<sizes["native"]
    return dict(parameters=n,dimensions=list(widths),updates=len(draws),weights_and_moments_bit_equal=True,
                allocated_moment_bytes=sizes,torch=str(torch.__version__))


if __name__=="__main__":
    torch.set_num_threads(2)
    with TemporaryDirectory() as tmp:
        result=check(Path(tmp)/"fixture")
        result["encoder_widths"]=check(Path(tmp)/"encoder",(64,128,1),120_011)
    Path(__file__).with_name("compact-sparse-check.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)

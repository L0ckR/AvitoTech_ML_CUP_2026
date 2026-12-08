"""Check which pieces of a compact shard can be cached independently of grouping."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .. import inputs, train
from avito_ranker.model import dense


def from_rank2(numeric,mask,count,rank2):
    # Native rank2 uses twice the one-based midrank and zero for NaN.
    # Public dense uses strict comparisons against every observed candidate.
    numerator=torch.where(rank2==0,-.5,rank2.float()*.5-1.)
    below_zero=((numeric<0)&mask[...,None]).sum(1,keepdim=True)
    equal_zero=((numeric==0)&mask[...,None]).sum(1,keepdim=True)
    # The raw value of a padded row is 0. Its official percentile is still
    # defined, even though that row never contributes to the ranking loss.
    numerator=torch.where(mask[...,None],numerator,below_zero.float()+.5*(equal_zero-1).float())
    return numerator/(count-1.).clamp_min(1)[...,None]


def main():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    s,block,lut=train.prepare("val",0,train.vectors("val"),"cpu")
    # Chunking bounds temporary float32 conversion to 4 MiB, only 4 bytes of
    # persistent storage per compact item ID. Preserve division, not reciprocal.
    norms=torch.cat([part.float().norm(dim=-1) for part in lut.split(8192)])
    toy=torch.tensor([[-1.,0.,0.,float("nan"),0.,0.]])[:,:,None]
    real=torch.tensor([[True,True,True,True,False,False]])
    count=real.sum(1,keepdim=True).float()
    want=dense._percentile_rank(toy[:,:,0],real,count)
    got=from_rank2(toy,real,count,torch.tensor([2,5,5,0,0,0]).reshape(1,6,1))[:,:,0]
    torch.testing.assert_close(want,got,atol=0,rtol=0)
    rows=[]
    for ids in np.array_split(np.arange(len(s)),28):
        b=inputs.convert(block,ids,lut)
        meta=block.batch(ids)
        checks={}
        for name,key in (("candidate","idx"),("history","hidx")):
            idx=meta[key]
            raw=lut[idx.long().clamp_min(0)].float().masked_fill((idx<0)[...,None],0.)
            denom=norms[idx.long().clamp_min(0)].masked_fill(idx<0,0.)
            c=raw/denom.clamp_min(1e-12)[...,None]
            actual=getattr(b,name+"_unit")
            checks[name]=torch.equal(c,actual)
            if not checks[name] or not torch.equal(F.normalize(raw,dim=-1),actual):
                raise RuntimeError("Indexed norm normalization differs")
        mask=b.candidate_mask
        count=mask.float().sum(1,keepdim=True)
        raw=torch.stack([dense._percentile_rank(x,mask,count) for x in b.candidate_numeric.unbind(-1)],-1)
        rank2=block.tensors["rank2"][b.candidate_row].float()
        staged=from_rank2(b.candidate_numeric,mask,count,rank2)
        diff=(raw-staged).abs()
        if diff.any():
            raise RuntimeError("Stored midranks do not reproduce the public raw numeric ranks")
        rows.append(dict(candidates=int(mask.sum()),history=int(b.history_mask.sum()),
                         rank2_differences=int(diff.count_nonzero()),rank2_max_abs=float(diff.max())))
    result=dict(feeds=len(s),lut_items=len(lut),candidates=sum(r["candidates"] for r in rows),
                history_occurrences=sum(r["history"] for r in rows),candidate_and_history_units_exact=True,
                stored_raw_numeric_rank2_differences_including_padding=sum(r["rank2_differences"] for r in rows),
                stored_raw_numeric_rank2_max_abs=max(r["rank2_max_abs"] for r in rows),
                nan_ties_padding_fixture_exact=True)
    Path(__file__).with_name("cache-cpu.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()

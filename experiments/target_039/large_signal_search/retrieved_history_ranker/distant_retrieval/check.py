"""Audit category, recency, raw cosine and matched slot counts on original official histories."""
import json

import numpy as np
import torch

from . import forecast, slots
from .. import evaluate as ev, train
from ..collab_input import continue_graph as graph


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    bank=train.get_bank("val","mmap","cpu")
    totals=dict(batches=0,candidates=0,eligible=0,changed=0,individual_replacements=0)
    for part in (0,1,2):
        source,block,lut=train.prepare("val",part,bank,"cpu")
        convert=graph.converter_for(source)
        for ids in train.batches(source,np.arange(len(source)),64,np.random.default_rng(99),False):
            batch=convert(block,ids,lut)
            with torch.autocast("cpu",dtype=torch.bfloat16):
                cosine=torch.einsum("bmd,bkd->bmk",batch.candidate_unit,batch.history_unit)*batch.history_has_embedding[:,None,:]
            route=slots.choose(batch,cosine)
            diff=route.returned!=route.native
            torch.testing.assert_close(diff,route.control!=route.native)
            torch.testing.assert_close(diff.sum(-1),route.replaced)
            checked=diff.nonzero()
            if len(checked):
                b,i,s=checked.T
                real=route.returned[b,i,s]
                sham=route.control[b,i,s]
                true_cat=batch.candidate_category[b,i]
                assert (real>=32).all() and (sham>=32).all()
                assert batch.history_has_embedding[b,real].all() and batch.history_has_embedding[b,sham].all()
                assert (batch.history_category[b,real]==true_cat).all() and (batch.history_category[b,sham]!=true_cat).all()
                assert not ((batch.history_category[b,:32]==true_cat[:,None]) & batch.history_mask[b,:32]).any()
            for table in (route.returned,route.control):
                ordered=table.sort(dim=-1).values
                assert not (ordered[:,:,1:]==ordered[:,:,:-1]).any()
            totals["batches"]+=1
            totals["candidates"]+=int(batch.candidate_mask.sum())
            totals["eligible"]+=int(route.eligible.sum())
            totals["changed"]+=int(route.changed.sum())
            totals["individual_replacements"]+=int(diff.sum())
    if not totals["individual_replacements"]:
        raise ValueError("No observed historical interventions")
    ev.write_report(forecast.HERE/"routing-audit.json",dict(**totals,validation_shards=[0,1,2],source_hash=ev.sha(forecast.HERE/"slots.py")))
    print(json.dumps(totals),flush=True)


if __name__=="__main__":
    run()

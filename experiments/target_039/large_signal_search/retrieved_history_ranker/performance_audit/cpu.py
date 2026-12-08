"""Standalone CPU audit of the original ranker. No training files are modified."""
from collections import Counter, defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from .. import extras, inputs, train
from ..collab_input.adapter import CollabInput, expand_model
from ..collab_input.continue_graph import schedule
from ..collab_input.pair import excluded_buyers
from ..muon import make_optimizers
from avito_ranker.model import dense


def percentile_sorted(x, mask, count):
    usable = mask & ~x.isnan()
    limit = usable.sum(1, keepdim=True)
    ordered = x.masked_fill(~usable, float("inf")).sort(-1).values
    query = x.contiguous()
    below = torch.searchsorted(ordered, query).minimum(limit)
    through = torch.searchsorted(ordered, query, right=True).minimum(limit)
    below.masked_fill_(query.isnan(), 0)
    through.masked_fill_(query.isnan(), 0)
    return (below.float() + .5*(through-below-1).float()) / (count-1).clamp_min(1)


def med_ms(function, repeats=7):
    function()
    times = []
    for _ in range(repeats):
        start = perf_counter()
        function()
        times.append((perf_counter() - start)*1000)
    return median(times)


def timed(original, name, measures):
    def run(*args, **kwargs):
        start = perf_counter()
        result = original(*args, **kwargs)
        measures[name] += 1000*(perf_counter() - start)
        return result
    return run


def profile(ids, graph, lut, model):
    def convert():
        return graph.convert(ids, lut)
    b = convert()
    original = model.dense_features(b)
    base = dense._percentile_rank
    rows = {}
    for replacement in (False, True):
        sections = defaultdict(float)
        with ExitStack() as stack:
            for module, name in ((dense, "_percentile_rank"), (dense, "_history_similarity"),
                                 (dense, "_category_affinity"), (extras, "_history"),
                                 (inputs, "dense_extra")):
                fn = percentile_sorted if replacement and name == "_percentile_rank" else getattr(module, name)
                stack.enter_context(patch.object(module, name, timed(fn, name, sections)))
            conversion = med_ms(convert)
            calculation = med_ms(lambda: model.dense_features(b))
            now = model.dense_features(b)
        torch.testing.assert_close(original, now, rtol=0, atol=0)
        rows["sorted" if replacement else "original"] = dict(
            convert_ms=conversion, dense_ms=calculation,
            phase_mean_ms={k:v/(8 if k in ("_history","dense_extra") else 9) for k,v in sections.items()})
    # In one padded batch each feed has the same dimensions/contraction schedule.
    # An alternative gather may assemble the exact same real feed with different padding.
    separate = []
    for i, feed_id in enumerate(ids):
        one = graph.convert(np.array([feed_id]), lut)
        want = original[i,:one.feed_size.item()]
        got = model.dense_features(one)[0]
        difference = (want-got).abs()
        separate.append(dict(n=int(one.feed_size.item()), different=int(difference.count_nonzero()),
                             max_abs=float(difference.max()), columns=torch.where(difference.any(0))[0].tolist(),
                             max_base_rank_delta=float(difference[:,[2,5,8,11,14,52,54,56,58,60]].max())))
    return dict(n=len(ids), candidates=int(b.candidate_mask.sum()), width=int(b.candidate_mask.shape[1]),
                hwidth=int(b.history_mask.shape[1]), timing=rows, separate=separate)


def sampler():
    j=84
    part=int(schedule()[j])
    shard=train.Shard("train",part)
    eligible=np.flatnonzero(~np.isin(shard.uid,excluded_buyers()))
    plans = {}
    width, shape = {}, {}
    for seed in (42,666):
        groups=list(train.optimizer_batches(train.batches(shard,eligible,128,np.random.default_rng(1579*seed+j),True)))
        plans[seed]=[[tuple(int(i) for i in take) for take in group] for group in groups]
        width[seed]={}
        shape[seed]={}
        for group in groups:
            for take in group:
                size = int(shard.size[take].max())
                for feed in take:
                    width[seed][feed]=size
                    shape[seed][feed]=(len(take),size)
    sets=[{frozenset(t) for g in plans[s] for t in g} for s in (42,666)]
    return dict(part=part,shard_plan_zero_index=j,feeds=len(eligible), updates=[len(g) for g in plans.values()],
                microbatches=[sum(map(len,g)) for g in plans.values()], identical_unordered_microbatches=len(sets[0]&sets[1]),
                same_padded_feed_width=sum(int(width[42][i]==width[666][i]) for i in eligible),
                same_batch_shape_excluding_history=sum(int(shape[42][i]==shape[666][i]) for i in eligible))


def main():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    x = torch.tensor([[float("nan"), float("inf"),float("-inf"),1.,1.,float("inf"),5.],
                      [1.,1.,1.,1.,float("nan"),3.,2.]])
    mask = torch.tensor([[1,1,1,1,1,0,0],[1,0,0,0,1,0,1]],dtype=torch.bool)
    n = mask.float().sum(1,keepdim=True)
    torch.testing.assert_close(percentile_sorted(x,mask,n),dense._percentile_rank(x,mask,n),atol=0,rtol=0)
    shard, block, lut = train.prepare("val",0,train.vectors("val"),"cpu")
    graph=CollabInput(block)
    model=expand_model(inputs.new_model()).eval()
    results=dict(batch_plans=sampler(), bands={})
    for name,lo,hi in (("short",17,32),("medium",65,96),("long",161,192)):
        ids=np.flatnonzero((shard.size>=lo)&(shard.size<=hi))[:8]
        results["bands"][name]=profile(ids,graph,lut,model)
    opts=make_optimizers(model)
    shapes=Counter(tuple(p.shape) for group in opts[1].param_groups for p in group["params"])
    results["muon_shapes"]={str(k):v for k,v in shapes.items()}
    results["total_muon_tensors"]=sum(shapes.values())
    output=Path(__file__).with_name("cpu.json")
    output.write_text(json.dumps(results,indent=2)+"\n")
    print("Saved",output)


if __name__=="__main__":
    main()

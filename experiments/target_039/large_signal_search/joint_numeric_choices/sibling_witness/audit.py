"""Recompute leave-one-out category evidence directly, item by item, on actual feeds."""
import json

import numpy as np
from .evaluate import HERE, evidence
from ...exact_covisits.recent.evaluate import arrays
from ...sequential_transducer.context_readout.fit import make_baseline
from ...target_guided_updates.evaluate import components, sup


def main():
    data,base,_,_=make_baseline()
    keys,old,recent=arrays("val")
    feed=data["f"]
    item=data["i"]
    cat=sup("val","cat").astype("i4")
    starts,sizes=components(feed)
    flags=np.column_stack([old,recent]).astype(bool)
    rng=np.random.default_rng(113796)
    raw_count=0
    max_error=0.
    for group in rng.choice(len(starts),25,replace=False):
        s=starts[group]
        n=sizes[group]
        ix=slice(s,s+n)
        bins=np.empty(n,"i4")
        bins[np.lexsort((item[ix],-base[ix]))]=np.arange(n)*10//n
        marks=flags[ix]
        recipient=~marks.any(1)
        category=cat[ix]
        eligible,value=evidence(category,bins,marks,recipient)
        for j in rng.choice(n,min(n,15),replace=False):
            other=np.arange(n)!=j
            sibling=other & (category==category[j])
            assert eligible[j]==(recipient[j] and marks[sibling].any())
            expectation=np.zeros(2)
            for k in np.flatnonzero(sibling):
                pool=(bins==bins[k]) & other
                expectation+=marks[pool].mean(0)
            expected=(marks[sibling].sum(0)-expectation)/np.sqrt(1.+expectation)
            max_error=max(max_error,float(np.max(np.abs(expected-value[j]))))
            raw_count+=1
    assert max_error<1e-12
    result=dict(real_slates=25,focal_candidates=raw_count,max_abs_residual_error=max_error)
    (HERE/"audit.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()

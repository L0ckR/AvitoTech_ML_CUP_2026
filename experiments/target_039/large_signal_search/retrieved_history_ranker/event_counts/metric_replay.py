"""Check held full NDCG and first-place changes by sorting every feed separately."""
import json
import math

import numpy as np
from . import readout
from .source import HERE,atomic_json


def rank(y, item, scores, weights, ideal):
    # Python sorts complete tuples, including a negative-before-positive tie rule.
    order=sorted(range(len(y)),key=lambda j:(-float(scores[j]),int(y[j]),int(item[j])))
    if not ideal:return 1.,int(y[order[0]])
    return math.fsum(float(weights[p]) for p,j in enumerate(order) if y[j])/ideal,int(y[order[0]])


def main():
    frozen=json.loads((HERE/'frozen.json').read_text())
    report=json.loads((HERE/'results.json').read_text())
    d, counts, _, __, parent, sha=readout.inputs()
    if sha!=frozen['feature_sha256']:raise ValueError('Frozen input hash changed')
    off=d['off'];common,typed=readout.directions(counts,off,frozen['model'])
    common_dose=frozen['arms']['frequency']['dose'];typed_dose=frozen['arms']['frequency_and_types']['dose']
    discounts=1/np.log2(np.arange(2,np.diff(off).max()+2,dtype='f8'))
    result={}
    for period in ('early','late'):
        vals=[];top=[]
        for i in np.flatnonzero(d[period]):
            span=slice(off[i],off[i+1]);y=d['y'][span];it=d['i'][span];b=parent[span]
            raw=b.astype('f8');disp=raw.std();z=(raw-raw.mean())/(disp if disp>0 else 1)
            def apply(s,w):return b if w==0 else (z+w*s[span]).astype('f4')
            vectors=(b,apply(common,common_dose),apply(typed,typed_dose),apply(common,typed_dose))
            ideal=math.fsum(discounts[:int(y.sum())]);rows=[rank(y,it,s,discounts,ideal) for s in vectors]
            vals.append([a for a,_ in rows]);top.append([b for _,b in rows])
        score=np.asarray(vals);top=np.asarray(top)
        base=float(score[:,0].mean());r=report['waves'][period]
        np.testing.assert_allclose(r['parent_ndcg'],base,rtol=0,atol=1e-12)
        delta={}
        for j,key in enumerate(('frequency','frequency_and_types','frequency_at_typed_dose'),1):
            gain=score[:,j]-score[:,0];fixed=int((top[:,j]>top[:,0]).sum());spoilt=int((top[:,j]<top[:,0]).sum())
            np.testing.assert_allclose(gain.mean(),r['arms'][key]['delta'],rtol=0,atol=1e-12)
            if (fixed,spoilt)!=(r['arms'][key]['top1_helped'],r['arms'][key]['top1_hurt']):raise ValueError('Top1 mismatch')
            delta[key]=dict(delta=float(gain.mean()),top1_fixed=fixed,top1_hurt=spoilt)
        selected=float((score[:,2]-score[:,3]).mean())
        np.testing.assert_allclose(selected,r['types_vs_frequency_at_equal_dose']['delta'],rtol=0,atol=1e-12)
        result[period]=dict(feeds=len(vals),baseline=base,arms=delta,equal_dose_delta=selected)
    atomic_json(HERE/'replay.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()

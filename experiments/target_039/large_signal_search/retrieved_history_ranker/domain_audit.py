"""Check the positional teacher's permutation null, independence from labels and the shard API."""
import itertools
import json
from time import perf_counter

import numpy as np
from scipy.stats import rankdata

from .domain import HERE,exploration,calibration,rank_center,score,statistics
from .domain_fit import Unlabelled


class Official:
    def __init__(self,split,n):
        self.split, self.n=split,n
    def __len__(self): return self.n


def main():
    a=np.array([2.,1.,5.,5.,4.,3.])
    b=np.array([0.,2.,8.,4.,11.,12.])
    g=np.zeros(6,'i4')
    ar,_=rank_center(a,g);br,_=rank_center(-b,g)
    d=np.linalg.norm(ar)*np.linalg.norm(br)
    null=np.array([ar[list(perm)]@br/d*np.sqrt(5.) for perm in itertools.permutations(range(6))])
    np.testing.assert_allclose((null.mean(),null.var()),(0.,1.),atol=1e-12)
    cfg,_=calibration()
    rows=[]
    for part in (0,73,411):
        sh=Unlabelled(part)
        t=perf_counter();p=exploration(sh);cold=perf_counter()-t
        t=perf_counter();replay=exploration(sh);warm=perf_counter()-t
        np.testing.assert_array_equal(p,replay)
        assert p.dtype==np.float32 and p.shape==(len(sh),)
        assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all() and (p[sh.size<50]==0).all()
        v=score(sh,cfg['proxy']);z,_,valid,_=statistics(sh,cfg['proxy'])
        rng=np.random.default_rng(6817)
        chosen=rng.choice(np.flatnonzero(valid),40,replace=False)
        err=0.
        for j in chosen:
            sl=slice(sh.offset[j],sh.offset[j+1])
            r1=rankdata(v[sl]);r2=rankdata(-sh.pos[sl].astype('i4'))
            expected=np.corrcoef(r1,r2)[0,1]*np.sqrt(sh.size[j]-1.)
            err=max(err,abs(expected-z[j]))
        assert err<2e-10
        rows.append(dict(part=part,feeds=len(sh),eligible=int(valid.sum()),score_above_half=int((p>.5).sum()),
                    score_above_nine_tenths=int((p>.9).sum()),average_eligible=float(p[valid].mean()),
                    seconds_first_access=cold,seconds_second_access=warm,max_literal_spearman_error=float(err)))
    for split in ('val','test'):
        pp=exploration(Official(split,32));np.testing.assert_array_equal(pp,np.ones(32,'f4'))
    out=dict(exact_null_permutations=len(null),null_mean=float(null.mean()),null_variance=float(null.var()),
             official_without_label_or_position_fields=True,train_loader_has_no_target=not hasattr(sh,'target'),shards=rows)
    (HERE/'domain-audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out,flush=True)

if __name__=='__main__':main()

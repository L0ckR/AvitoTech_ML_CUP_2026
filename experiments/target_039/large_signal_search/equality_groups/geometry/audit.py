"""Numerically check leave-an-entire-entity-out predictions against direct independent ridge refits."""
import json
import numpy as np
import polars as pl
from .build import HERE,WORK,ENTITIES,LO,HI,dictionary,groups
from .score import kernel
from ...market.graph import RAW_VAL


def main():
    table=dictionary(ENTITIES/'refined.npz')
    with np.load(WORK/'production.npz') as z:
        K=kernel(z['corr']);mu=z['mu']
    with np.load(WORK/'validation.npz') as z:
        stored=z['audit']
    stored=stored[stored[:,1]==0]
    unique=np.unique(stored[:,0]).astype(int);rng=np.random.default_rng(7510)
    feeds=rng.choice(unique,200,replace=False)
    raw=pl.scan_parquet(str(RAW_VAL/'impressions/*.parquet')).filter(pl.col('feed_id').is_in(feeds)).select('feed_id','item_id','f2').collect()
    error=[];identical_to_own_measurement=0
    for row in raw.iter_rows(named=True):
        g=groups(np.array(row['item_id']),table)
        v=np.array(row['f2'],dtype=np.float32)
        use=(g>0)&(v>LO)&(v<HI)
        o=np.unique(g[use]); y=np.array([v[(g==j)&use].astype(float).mean() for j in o])
        s=stored[stored[:,0]==row['feed_id']]
        assert len(o)==len(s)
        np.testing.assert_allclose(s[:,3],y,rtol=0,atol=5e-7)
        for j,entity in enumerate(o):
            mask=o!=entity
            src=o[mask];A=K[np.ix_(src,src)].astype(float)+.5*np.eye(len(src))
            want=mu[entity]+K[entity,src]@np.linalg.solve(A,y[mask]-mu[src])
            error.append(abs(want-s[j,11]));identical_to_own_measurement+=int(abs(want-y[j])<1e-6)
    assert max(error)<1e-5
    result=dict(feeds=len(raw),complete_group_refits=len(error),max_error=float(max(error)),
                first_value_absolute_tolerance=5e-7,refit_tolerance=1e-5,near_exact_absolute_1e6=identical_to_own_measurement)
    (HERE/'audit.json').write_text(json.dumps(result,indent=2)+'\n');print(result)

if __name__=='__main__':main()

"""Predict two genuinely future unselected presentations of a pair catalog known before CUT."""
import json
import numpy as np
import polars as pl
from .stage import WORK,HERE,SOURCE
from .estimate import previous_scores,auc
from ..reversed_exposures.choices import CUT

def main():
    a=np.fromfile(WORK/'events.bin',dtype='i4').reshape(-1,13)
    a=a[np.lexsort((a[:,1],a[:,2],a[:,0]))]
    e=pl.read_parquet(WORK/'edge.parquet')
    early=pl.read_parquet(SOURCE/'panel.parquet').filter(~pl.col('held'))
    assert early['timestamp'].max()<CUT
    ids=np.searchsorted(e['key'].to_numpy(),early['key'].unique().sort().to_numpy())
    start=np.r_[0,np.cumsum(np.bincount(a[:,0],minlength=len(e)))]
    # Choose the first two future observations with different timestamps, irrespective of order or outcomes.
    rng=np.random.default_rng(20261120); blocks=[]; eligible_prior=0
    for k in ids:
        x=a[start[k]:start[k+1]];j=np.searchsorted(x[:,2],CUT)
        h=x[:j]
        if len(h)<4 or h[:,3].min()==h[:,3].max(): continue
        eligible_prior+=1
        if j>=len(x):continue
        second=np.searchsorted(x[:,2],x[j,2],side='right')
        if second>=len(x):continue
        obs=x[[j,second]]
        assert h[:,2].max()<CUT<=obs[0,2]<obs[1,2]
        scores,mu=previous_scores(h,obs,CUT,rng)
        scores=np.asarray(scores)
        blocks.append(np.column_stack((obs[:,3],np.repeat(mu,2),scores,obs[:,1])))
    z=np.asarray(blocks)
    y=z[:,:,0]
    # Equal weight per pair (each has exactly two observations), cross-order comparisons get one vote.
    switch=y[:,0]!=y[:,1]
    out=dict(known_pairs=len(ids),with_prior=eligible_prior,with_two_future_unselected=len(y),
             unique_external_buyers=len(np.unique(z[:,:,-1])),future_crossovers=int(switch.sum()),by_arm={})
    ref=(z[:,:,1]-y)**2
    for j,name in enumerate(['pair_prevalence','historical_menu','shuffled_history']):
        p=z[:,:,j+1];d=p[:,1]-p[:,0]
        b=(p-y)**2
        out['by_arm'][name]=dict(brier=float(b.mean()),brier_gain_against_prevalence=float((ref-b).mean()),
            individual_auc=auc(y.ravel(),p.ravel()),cross_order_auc=auc(y[switch,1],d[switch]),
            cross_order_tie_half_accuracy=float(np.mean(((2*y[switch,1]-1)*d[switch]>0)+.5*(d[switch]==0))))
    (HERE/'outcome_blind.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(out,flush=True)
if __name__=='__main__':main()

"""Inspect exact anonymous user-vector repeats as an additional check on unresolved identity."""
import json
from pathlib import Path
import numpy as np
import polars as pl

from ....graph_tokens_full.data import HERE as GRAPH
from experiments.target_039.learner.fit import FIT_END
from ....sequential_transducer.data import RAW
from .common import digest, partition


def main():
    raw=pl.read_parquet(str(RAW['val']/'impressions/*.parquet'),
        columns=['feed_id','user_id','timestamp','user_embedding']).sort('timestamp','feed_id')
    f,u,t=(raw[k].to_numpy() for k in ('feed_id','user_id','timestamp'))
    x=np.array(raw['user_embedding'].to_list(),dtype='f4')
    known=u>0
    past=t<=FIT_END
    allowed=np.flatnonzero(past & ~np.isin(u,np.unique(u[~past&known])))
    cut=int(np.median(t[allowed]));held=allowed[t[allowed]>cut]
    earlier=allowed[t[allowed]<=cut]
    fit=earlier[~np.isin(u[earlier],np.unique(u[held][u[held]>0]))]
    old=json.loads((GRAPH/'half-results.json').read_text())['split']
    assert digest(f[fit])==old['training_ids_sha256'] and digest(f[held])==old['hold_ids_sha256']
    # Only meaningful, nonzero vectors are a potential quasi-identifier.
    nz=np.any(x!=0,axis=1)
    _,sig=np.unique(x,axis=0,return_inverse=True)
    fold=partition(f,u,fit)
    def count(a,b):
        common=np.intersect1d(sig[a[nz[a]]],sig[b[nz[b]]])
        return dict(distinct=len(common),left=int(np.isin(sig[a],common).sum()),right=int(np.isin(sig[b],common).sum()))
    check=dict(fit=len(fit),held=len(held),unknown_fit=int((u[fit]<=0).sum()),unknown_held=int((u[held]<=0).sum()),
        whole_fit_to_held_nonzero=count(fit,held),unknown_fit_to_any_held=count(fit[~known[fit]],held),
        whole_fit_to_unknown_held=count(fit,held[~known[held]]),folds=[count(fit[fold==k],fit[fold!=k]) for k in range(3)],
        zero_user_vectors_fit=int((~nz[fit]).sum()),zero_user_vectors_held=int((~nz[held]).sum()))
    path=Path(__file__).resolve().parent/'identity.json'
    path.write_text(json.dumps(check,indent=2)+'\n')
    print(check)
if __name__=='__main__':main()

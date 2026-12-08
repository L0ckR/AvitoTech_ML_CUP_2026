"""Compute source graph affinities for the same candidates as the bounded ranker arms."""
import json
import numpy as np
import polars as pl
from ..dec04_native.panel import FLAT, OUT as NATIVE
from ..dec04_exposure.matrix import OUT as EXPOSURE
from ..dec04_signal.graph_features import extract

OUT=NATIVE.parent/'dec04_bounded_features'

def metadata():
    OUT.mkdir(exist_ok=True,parents=True)
    with np.load(NATIVE/'panel-context-gaps.npz') as p:
        panel=p['roster']
        native=panel[p['adapted']]
    with np.load(EXPOSURE/'train/roster.npz') as r:
        ids=np.union1d(native,r['ids'])
    assert np.isin(ids,panel).all()
    meta=pl.read_parquet(FLAT/'train/feeds.parquet')
    sizes=meta['M'].to_numpy()[ids].astype('i8')
    np.savez(OUT/'roster.npz',ids=ids,starts=np.r_[0,np.cumsum(sizes)])
    return ids

if __name__=='__main__': extract('train',metadata(),OUT/'train-graph.npy')

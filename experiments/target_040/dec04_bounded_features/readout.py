"""Measure whether a time-safe item prior adds to a held-out full scoring model."""
import numpy as np
from .collect import OUT
from ..dec04_ensemble.mixer import layout
from ..dec04_signal.competition import load
from ..dec04_signal.fit import center
from ..dec04_neighbour.evaluate import run

def features(s):
    folder=OUT/'readout'
    folder.mkdir(exist_ok=True,parents=True)
    t,off,n,g=layout(s)
    a=np.load(OUT/f'{s}-priors.npy').astype('f4')
    age=center(np.nan_to_num(load(s,'cand_f4').astype('f4'),nan=0.)[:,None],n)[:,0]
    support=(a[:,0]>0)|(a[:,1]>0)
    x=np.column_stack([a,age*support,age[:,None]*a[:,[0,1,2,4,6,9,10,11]],a[:,7]*a[:,5],a[:,7]*a[:,9]])
    assert np.isfinite(x).all()
    np.save(folder/f'{s}-features.npy',x.astype('f4'))

if __name__=='__main__':
    for s in ('val','test'): features(s)
    for name in ('fdx','content'):run(name,OUT/'readout')

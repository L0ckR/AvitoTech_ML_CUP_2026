"""Pre-impression item and within-slate numeric fields in a fixed, documented order."""
from pathlib import Path
import numpy as np

WORK = Path("/tmp/avito-supervised-item-identity/crossed-context")
WIDTH = 40


def features(x, rank, size):
    x=np.asarray(x,dtype="f4")
    r=np.asarray(rank,dtype="f4")
    n=np.asarray(size).reshape(-1)
    if x.ndim!=2 or x.shape[1]!=5 or x.shape!=r.shape or len(x)!=len(n):
        raise ValueError("Expected n×5 raw and normalized ranks, one slate length per row")
    return np.concatenate([x,x*x,(x==0).astype("f4"),r,r*r,x*r,
                           r*(n<=50)[:,None],r*(n>=120)[:,None]],axis=1)

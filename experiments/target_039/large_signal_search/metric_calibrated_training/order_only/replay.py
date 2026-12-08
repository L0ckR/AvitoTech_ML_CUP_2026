"""Validate the fixed-grid positional integral on the observed slate length range."""
import numpy as np

from .common import HERE, SOURCE, WORK, objective, save, setup
from .fit import blocks


def main():
    with np.load(SOURCE/'data.npz') as archive:d={k:archive[k] for k in archive.files}
    fit=np.flatnonzero(d['fit']);n=np.diff(d['off'])[fit]
    rng=np.random.default_rng(290169)
    filtered=np.r_[rng.choice(len(fit),125,replace=False),np.argmin(n),np.argmax(n)]
    use=np.unique(filtered)
    z0=setup(d,fit[use],step=.32);z1=setup(d,fit[use],step=.16)
    key={int(f):k for k,f in enumerate(fit)}
    stored=blocks(d)
    ref=np.concatenate([stored['h'][stored['off'][j]:stored['off'][j+1]] for j in use])
    np.testing.assert_array_equal(ref,z0['h'])
    residual=np.load(WORK/'order-42.npy')[z0['rows']].astype('f8')
    v=z0['b']+residual/8
    dummy=np.zeros(len(v),'f4')
    check={}
    for mode in (0,1):
        initial=objective(z0,v,dummy,[0.],mode)
        errors=[float(np.max(np.abs(objective(z0,replayed,dummy,[0.],mode)-initial))) for replayed in (v*2.85-3.,np.exp(.3*v),v**3+v)]
        assert max(errors)==0.;check[str(mode)]=errors
    maxerr=float(np.abs(z1['h']-z0['h']).max())
    assert maxerr<1e-6,maxerr
    save('replay.json',dict(feeds=len(use),candidates=len(v),width=[int(n[use].min()),int(n[use].max())],
        max_halved_quadrature_error=maxerr,actual_monotone_max_per_feed=check,stored_slot_utilities_exact=True))


if __name__=='__main__':main()

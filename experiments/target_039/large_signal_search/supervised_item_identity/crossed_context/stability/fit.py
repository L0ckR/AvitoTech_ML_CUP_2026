"""Identify contextual directions on source quartets and penalize real single-display variation."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .. import run as core
from ..fields import WIDTH, WORK
from ...model import save_json,digest


HERE=Path(__file__).resolve().parent
OUT=WORK/"stability"


def solve(d,offset,keep,C):
    if not keep.any():
        return np.zeros(d.shape[1])
    scale=np.maximum(np.sqrt(np.square(d[:,keep]).mean(0)),np.sqrt(np.diag(C)[keep])).clip(1e-5)
    X=d[:,keep]/scale
    metric=np.eye(len(scale))+C[keep][:,keep]/(scale[:,None]*scale[None,:])
    def objective(coef):
        logits=offset+X@coef
        grad_penalty=.1*metric@coef
        return np.logaddexp(0.,-logits).mean()+.5*coef@grad_penalty, -(X.T@expit(-logits))/len(X)+grad_penalty
    res=minimize(objective,np.zeros(len(scale)),jac=True,method="L-BFGS-B",
                 options=dict(maxiter=240,gtol=2e-8,ftol=1e-13))
    assert res.success and np.linalg.norm(res.jac,np.inf)<1e-5
    beta=np.zeros(d.shape[1])
    beta[keep]=res.x/scale
    return beta


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    with np.load(WORK/"train.npz") as src:
        dx=src["diff"].astype("f8");nu=src["nu"]
    d=dx.sum(1); ctx=nu.sum(1)
    count=(np.abs(d)>1e-6).sum(0);keep=count>=100
    C=np.load(WORK/"source-moment.npy")
    assert C.shape==(WIDTH,WIDTH) and np.linalg.eigvalsh(C).min()>-1e-7
    b0=core.fit(ctx,0.,.025)
    off=ctx@b0
    beta=solve(d,off,keep,C)
    flip=np.ones(len(d));flip[np.random.default_rng(65773).permutation(len(d))[:len(d)//2]]=-1
    sham=solve(d*flip[:,None],off,keep,C)
    ordinary_nu=nu.reshape(-1,nu.shape[-1]); alt0=core.fit(ordinary_nu,0.,.025)
    alt=solve(dx.reshape(-1,WIDTH),ordinary_nu@alt0,keep,C)
    with np.load(WORK/"weights.npz") as old:
        old_sd={k:float(np.sqrt(old[k]@C@old[k])) for k in old.files}
    new_sd={}
    weights=dict(personal=beta,sham=sham,ordinary=alt)
    for arm,b in weights.items():
        new_sd[arm]=float(np.sqrt(b@C@b))
    np.savez(OUT/"weights.npz",**weights)
    scores={}
    for name in core.SETS:
        with np.load(WORK/(name+".npz")) as src:
            x=src["diff"].astype("f8").sum(1); raw=src["nu"].sum(1)
        cos=raw[:,-1]; offset=raw@b0; extra=x@beta
        scores[name]={k:core.accuracy(a) for k,a in dict(cosine=cos, nuisance=offset,
            real=extra,sham=x@sham,ordinary=x@alt,cos_plus_real=b0[-1]*cos+extra,
            cos_plus_sham=b0[-1]*cos+x@sham,cos_plus_ordinary=alt0[-1]*cos+x@alt,
            nuisance_plus_real=offset+extra,nuisance_plus_sham=offset+x@sham).items()}
    save_json(HERE/"source.json",dict(fit_pairs=len(d),nonzero_contrasts=count.tolist(),
              kept=np.flatnonzero(keep).tolist(),unsupported=np.flatnonzero(~keep).tolist(),
              prefit_single_source_rms=np.sqrt(np.diag(C)).tolist(),
              score_rms_on_ordinary_source_before=old_sd,score_rms_on_ordinary_source_after=new_sd,
              source_moment_sha256=digest(WORK/"source-moment.npy"),coefs_sha256=digest(OUT/"weights.npz"),
              scores=scores))
    print("support",keep.sum(),"RMS",old_sd,new_sd,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("train","export"));p.add_argument("--split",choices=("val","test"),default="val")
    a=p.parse_args()
    if a.action=="train": main()
    else: core.export(a.split,OUT)

"""Where incremental conditional prediction accuracy comes from, holding all feeding scores label-blind."""
import numpy as np
from ..data import ARCHIVE
from .stage import WORK,write


def main():
    d=np.load(ARCHIVE);score=np.load(WORK/'predictions.npz')
    off=d['off'];n=np.diff(off);g=np.repeat(np.arange(len(n)),n);y=d['y']>0
    k=np.add.reduceat(y.astype('i4'),off[:-1])
    idcg=np.r_[0.,np.cumsum(1/np.log2(np.arange(1,k.max()+1)+1))]
    target=1/idcg[k]
    s=score['value_static'].astype('f8');r=score['value_real'].astype('f8')
    delta=r-s;common=np.add.reduceat(delta,off[:-1])/n;within=delta-common[g]
    logdelta=np.log(r/s);u=np.add.reduceat(logdelta,off[:-1])/n;v=logdelta-u[g]
    report={}
    for p in ('fit','cal','early','late'):
        sel=d[p];pos=sel[g]&y;nn=sel.sum();wt=1/(nn*k[g[pos]])
        def mse(pred):
            return float(wt@((pred[pos]-target[g[pos]])**2))
        def rms(q):
            return float(np.sqrt(np.mean((np.add.reduceat(q*q,off[:-1])/n)[sel])))
        report[p]=dict(mse_static=mse(s),mse_add_feed_common_only=mse(s+common[g]),
            mse_add_candidate_specific_only=mse(s+within),mse_real=mse(r),common_log_delta_rms=rms(u[g]),
            candidate_specific_log_delta_rms=rms(v),positives=int(pos.sum()),feeds=int(nn))
    write('decomposition',report)
if __name__=='__main__':main()

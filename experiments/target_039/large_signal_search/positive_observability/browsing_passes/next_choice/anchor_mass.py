"""Retrospective probabilities of actual positives under the fixed first-item proposal."""
import numpy as np
from .data import WORK,ARCHIVE,save

def main():
    d=np.load(ARCHIVE);p=np.load(WORK/'val.npz')
    b=d['b'].astype('f8');y=d['y'];off=d['off'];ids=d['i'];valid=p['valid'];seed=p['seed']
    out={}
    for t in ('early','late'):
        samples=[]
        for j in np.flatnonzero(d[t]&valid):
            ii=np.arange(off[j],off[j+1]);v=np.exp(b[ii]-b[ii].max());v/=v.sum()
            ord_=np.lexsort((ids[ii],-b[ii]));top=ord_[:16]
            true=y[ii].astype(bool);a=seed[j]-ii[0]
            samples.append((v[true].sum(),v[a],(v[top]*true[top]).sum()/v[top].sum(),
                            float(a in top),float(true[ord_[0]]),int(np.flatnonzero(ord_==a)[0])+1))
        x=np.array(samples)
        out[t]=dict(rows=len(x),any_positive_mass_mean=float(x[:,0].mean()),
            designated_positive_mass_mean=float(x[:,1].mean()),top16_conditional_mass_actual_positive_mean=float(x[:,2].mean()),
            designated_positive_top16=int(x[:,3].sum()),top1_positive=int(x[:,4].sum()),designated_positive_rank_median=float(np.median(x[:,5])))
    save('anchor-mass',out)

if __name__=='__main__':main()

"""Investigate the sign-repeatability of f4 against source comparison timing and amplitude."""
import numpy as np
from .bank import DT,WORK,save


def main():
    r=np.memmap(WORK/'grouped.bin',mode='r',dtype=DT);pq=np.load(WORK/'matches.npz');c,q=r[pq['case']],r[pq['control']]
    t=np.load(WORK/'docs.npz')['time'];tc,tq=t[c['doc']],t[q['doc']]
    gap=tc.astype('i8')-tq;delta=c['x']-q['x']
    ids,ix=np.unique(c['item'],return_inverse=True);n=len(ids)
    a=(np.maximum(tc,tq)<1789344000);b=(np.minimum(tc,tq)>=1789344000)
    ct=c['cat'].astype('i4').clip(0,127);ccat=np.zeros(n,'i4');ccat[ix]=ct
    def means(mask,v):
        nu=np.bincount(ix[mask],minlength=n)
        return nu,np.bincount(ix[mask],weights=v[mask],minlength=n)/nu.clip(1)
    rng=np.random.default_rng(65277);summary={}
    for k in [3,4]:
        dx=delta[:,k].astype('f8')
        mu=np.bincount(ct[a],weights=dx[a],minlength=128)/np.bincount(ct[a],minlength=128).clip(1)
        n1,u=means(a,dx);n2,v=means(b,dx);_,strength=means(a,abs(dx))
        valid=(n1>0)&(n2>0)
        hist=np.mean((c['x'][:,k]+q['x'][:,k]).astype('f8').reshape(-1,1)/2.,axis=1)
        _,level=means(a,hist)
        # Match another source item on category, approximate sample support, prior
        # numeric level and magnitude of prior movement. No later values enter matching.
        strata=((ccat*5+np.digitize(n1,[1,2,4,8]))*5+np.digitize(level,[.1,.3,.6,.85]))*5+np.digitize(strength,[.0001,.003,.01,.04])
        ids0=np.flatnonzero(valid);don=ids0.copy()
        for g in np.unique(strata[ids0]):
            jj=np.flatnonzero(strata[ids0]==g);oo=jj[rng.permutation(len(jj))]
            don[oo]=ids0[np.roll(oo,1)]
        use=ids0!=don;ids0=ids0[use];don=don[use]
        def accuracy(x,y):return float(np.mean((x*y>1e-15)+.5*(abs(x*y)<=1e-15)))
        scores={}
        for threshold in [0,.001,.01]:
            ok=(np.abs(u[ids0])>=threshold)&(np.abs(v[ids0])>=threshold)
            j,other=ids0[ok],don[ok];g=ccat[j]
            scores[str(threshold)]=dict(items=len(j),true_centered=accuracy(u[j]-mu[g],v[j]-mu[g]) if len(j) else None,
                matched_id_centered=accuracy(u[other]-mu[g],v[j]-mu[g]) if len(j) else None,
                true_raw=accuracy(u[j],v[j]) if len(j) else None,matched_id_raw=accuracy(u[other],v[j]) if len(j) else None)
        eq=gap==0;changing=abs(dx)>1e-6
        summary['f'+str(k+1)]={'all_pairs':len(dx),'numerical_change_rate':float(changing.mean()),
              'median_abs_difference':float(np.median(abs(dx))),'pairs_same_timestamp':int(eq.sum()),
              'same_timestamp_change_rate':float(changing[eq].mean()),'median_abs_same_timestamp':float(np.median(abs(dx[eq]))),
              'corr_with_case_minus_control_timestamp':float(np.corrcoef(gap,dx)[0,1]),
              'sign_with_case_minus_control_timestamp_given_different':float((np.sign(dx[changing&~eq])==np.sign(gap[changing&~eq])).mean()),
              'repeatability':scores}
    save('clock_check',summary)


if __name__=='__main__':main()

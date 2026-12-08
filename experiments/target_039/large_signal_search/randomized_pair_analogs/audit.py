"""Independently enumerate both donor orientations and count distinct buyers by an exact Python loop."""
import numpy as np
from scipy.special import expit,logit
from .data import WORK,ARCHIVE,write
from .retrieve import project,permute


def main():
    d=dict(np.load(ARCHIVE));p=dict(np.load(WORK/'pairs.npz'));score=np.load(WORK/'votes.npy');x=np.load(WORK/'states.npy',mmap_mode='r')
    L,R,G=p['left'],p['right'],p['g']; uid=p['uid'][G]
    candidates=(d['cal']|d['early']|d['late'])[G]&(score[:,2]>=8);rng=np.random.default_rng(339831)
    probes=np.sort(rng.choice(np.flatnonzero(candidates),48,replace=False));train=p['eligible'][G]
    bank=np.flatnonzero(train&(d['y'][L]!=d['y'][R]));q=np.r_[bank,probes];directions,mid=project(x,p,np.flatnonzero(train),q)
    gap=d['b'][L[q]]-d['b'][R[q]];n=len(bank)
    sg,_=permute(d['y'][L[bank]].astype('f8'),uid[bank],p['bucket'][bank],directions[:n],mid[:n],gap[:n])
    biggest=0.;min_distinct=999
    for j,e in enumerate(probes):
        cell=np.flatnonzero(p['bucket'][bank]==p['bucket'][e]);j0=n+j;events=[]
        for h in cell:
            src=bank[h];up=int(uid[src]);assert up>0 and up!=uid[e]
            for s in (1,-1):
                a,b=(L[src],R[src]) if s==1 else (R[src],L[src])
                c0=(p['category'][a]==p['category'][L[e]]);c1=(p['category'][b]==p['category'][R[e]])
                affinity=.66*s*(directions[h]@directions[j0])+.34*(mid[h]@mid[j0])+.08*int(c0)+.08*int(c1)-.08*min(2,abs(s*gap[h]-gap[j0]))
                t=sg[h] if s==1 else 1-sg[h]
                events.append((affinity,up,int(d['y'][a]),t,expit(s*float(gap[h]))))
        events.sort(reverse=True);seen=set();votes=[]
        for ev in events:
            if ev[1] in seen:continue
            seen.add(ev[1]);votes.append(ev)
            if len(votes)==24:break
        m=len(votes);min_distinct=min(min_distinct,m)
        assert m==score[e,2]
        a=np.asarray(votes);w=np.exp((a[:,0]-a[0,0])/.105);w/=w.sum()
        eff=1/(w@w);pr=w@a[:,4]
        expected=np.clip(logit((eff*(w@a[:,2:4])+16*pr)/(eff+16))-logit(pr),-1.5,1.5)
        error=float(np.max(abs(expected-score[e,:2])));biggest=max(biggest,error)
    assert biggest<2e-5,biggest
    write('audit',dict(whole_bank= int(n),queries_with_exact_python_retrieval=len(probes),min_distinct_buyers=min_distinct,
          max_absolute_logit_difference=biggest,source_query_user_overlap=0))
if __name__=='__main__':main()

"""Slow independent Python replay of exact witnesses, donor halves and held-half scores."""
import json
import numpy as np
from .stage import WORK,HERE,ar,BANK,QUERY,CONTEXT,TRANSFER

def main():
    rng=np.random.default_rng(816263)
    z=ar(WORK,'features')
    q=np.load(WORK/'query.npz')
    qt=ar(QUERY,'query_item');qo=ar(QUERY,'query_off');hist=ar(QUERY,'history');ho=ar(QUERY,'hist_off')
    dp=ar(BANK,'demand-ptr');ep=ar(BANK,'shown-ptr');dd=ar(BANK,'demand-doc');ed=ar(BANK,'shown-doc')
    half=q['half'];cat=ar(TRANSFER,'category');perm=q['perm'];coords=ar(CONTEXT,'train-item');rows=ar(TRANSFER,'item-row')
    evt=ar(CONTEXT,'event-state');valid=ar(CONTEXT,'event-valid');snap=ar(CONTEXT,'donor-state')
    a_all=q['anchors'];c_all=q['category']
    take=np.unique(np.concatenate([rng.choice(np.flatnonzero(m),24,replace=False) for m in
       [z[:,0]==0,(z[:,0]==0)&(z[:,2]>=2),z[:,11]>0,(z[:,9]>0)&(z[:,10]==0),z[:,14]>0]]))
    checks=0;maxabs=0.
    for r in take:
        f=np.searchsorted(qo,r,side='right')-1;t=qt[r]
        if t<0:
            assert not np.any(z[r]);continue
        ids=dd[dp[t]:dp[t+1]]
        index=np.arange(dp[t],dp[t+1])
        shows=ed[ep[t]:ep[t+1]]
        assert np.all(np.diff(ids)>0) and np.all(np.diff(shows)>0)
        posts=set(ids)
        def others(v):
            return set(dd[dp[v]:dp[v+1]])&posts
        exact=any(others(v) for v in hist[ho[f]:ho[f+1]] if v>=0 and v!=t)
        anchors=list(dict.fromkeys(v for v in a_all[f] if v>=0 and perm[v]>=0 and cat[v]==c_all[r]))[:12]
        aa=np.array([v for v in anchors if v!=t and perm[v]!=t],dtype='i4')
        k=len(aa)
        expected=np.zeros(15);expected[:2]=exact,k
        if k>=2:
            contrast=[];counts=[]
            for h in (0,1):
                use=(half[ids]==h)&~np.isin(ids,shows)&(valid[index]>0)
                expose=(half[shows]==h)&~np.isin(shows,ids)&np.any(snap[shows],axis=1)
                j=int(use.sum());l=int(expose.sum());counts.extend((j,l))
                if j and l:contrast.append((evt[index[use]].mean(0)-snap[shows[expose]].mean(0))*np.sqrt(j/(j+4)*l/(l+4))/127.)
            expected[2]=min(counts)
        for h,arm in enumerate((aa,perm[aa])):
            witnesses=[others(v) for v in arm]
            single=any(witnesses[i]&witnesses[j] for i in range(k) for j in range(i))
            distinct=any(x!=y for i in range(k) for j in range(i) for x in witnesses[i] for y in witnesses[j])
            split=any(half[x]!=half[y] for i in range(k) for j in range(i) for x in witnesses[i] for y in witnesses[j])
            expected[9+3*h:12+3*h]=single,distinct,split
            if k>=2 and expected[2]>=2:
                vals=np.asarray(contrast)@coords[rows[arm]].astype('f8').T/127.
                order=np.argsort(-vals,kind='stable',axis=1)
                expected[3+h]=order[0,0]==order[1,0]
                for a in (0,1):
                    o=1-a
                    expected[5+h]+=.5*(vals[o,order[a,0]]-vals[o].mean())
                    if k>=3:expected[7+h]+=.5*(vals[o,order[a,:2]].mean()-vals[o].mean())
        np.testing.assert_allclose(z[r],expected,rtol=2e-5,atol=2e-6)
        maxabs=max(maxabs,np.max(np.abs(z[r]-expected)));checks+=1
    report=dict(seed=816263,sampled_rows=len(take),known_rows_replayed=checks,max_abs_difference=maxabs,
                columns=15,distinct_official_feeds=len(np.unique(np.searchsorted(qo,take,side='right')-1)),
                independent_checks=['direct set intersection for every full personal history ID','distinct witnesses and split membership',
                     'symmetric exclusion of overlapping display/action donors','half choice and external margin in float64',
                     'real and category/popularity matched sham, one and two anchors'])
    (HERE/'audit.json').write_text(json.dumps(report,indent=2)+'\n');print(report)

if __name__=='__main__':main()

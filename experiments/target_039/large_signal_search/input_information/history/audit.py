"""Independently replay signature and identity features on stratified raw candidates with NumPy."""
import numpy as np
from ...catalog_comparisons.agent.stage import WORK as CAND
from ...sequential_transducer.data import vectors
from .raw import save,WORK

MASK=(1<<64)-1


def hash64(k):
    k=(k+0x9e3779b97f4a7c15)&MASK
    k=((k^(k>>30))*0xbf58476d1ce4e5b9)&MASK
    k=((k^(k>>27))*0x94d049bb133111eb)&MASK
    return k^(k>>31)


def age(j):return int(j>=32)+int(j>=96)


def signature(x):
    peak=np.max(abs(x));zeros=np.count_nonzero(x==0);norm=np.linalg.norm(x)
    return int(np.digitize(norm,[255.75,256.25]))*9+int(np.digitize(peak,[70,90]))*3+int(np.digitize(zeros,[2,5]))


def reference(q,c,feed,ids,ix,cat,typ,source,vec):
    z=np.zeros(18)
    if q<0:return z,0
    candidate=vec[q].astype('f8')
    by_id={};missing=[]
    for j in np.flatnonzero(cat==c):
        if ix[j]>=0:by_id.setdefault(ids[j],j)
        else:missing.append(j)
    g=np.array(list(by_id.values()),int)
    if len(g)==0:return z,0
    def sim(j):
        v=vec[ix[j]].astype('f8')
        return np.dot(v,candidate)/(np.linalg.norm(v)*np.linalg.norm(candidate))
    labels={j:signature(vec[ix[j]].astype('f8')) for j in g}
    sims={j:sim(j) for j in g};null=labels.copy();cells={}
    for j in g:cells.setdefault((typ[j],source[j],age(j)),[]).append(j)
    for group in cells.values():
        order=sorted(group,key=lambda j:hash64((int(feed)<<32)^int(ids[j])^44639))
        for p,j in enumerate(order):null[j]=labels[order[(p+len(order)//2)%len(order)]]
    target=signature(candidate);shape=target%9;mode=target//9
    for a,keys in enumerate([labels,null]):
        for e,h in enumerate([g,g[typ[g]==typ[g[0]]]]):
            if len(h)<2:continue
            w=np.array([np.exp(8*sims[j])*2**(-j/64) for j in h]);w=w/w.sum()*len(w)
            lab=np.array([keys[j] for j in h]);amp=lab//9;env=lab%9
            def ratio(m,k=1):return np.log((k+w[m].sum())/(k+m.sum()))
            if a==0:z[e]=ratio(env==shape)
            offset=2+5*a
            if e==0:z[offset:offset+2]=[ratio(amp==mode),ratio(lab==target)-ratio(env==shape,3)]
            else:
                z[offset+2]=ratio(amp==mode)
                if min((amp==0).sum(),(amp==2).sum())>=2:
                    z[offset+3]=ratio(amp==mode);z[offset+4]=(mode-1)*(ratio(amp==2)-ratio(amp==0))
    pairs=[];seen=set()
    def neighbor(j):
        return next((e for e in range(j+1,min(len(ix),j+9)) if cat[e]==c and ix[e]>=0),None)
    for t in missing:
        if t>=64 or ids[t] in seen:continue
        seen.add(ids[t])
        p=next((j for j in missing if j>=t+4 and ids[j]==ids[t]),None)
        if p is None or neighbor(p) is None:continue
        options=[j for j in missing if j>=t+4 and ids[j]!=ids[t] and (typ[j],source[j],age(j))==(typ[p],source[p],age(p))
                 and neighbor(j) is not None and ids[neighbor(j)]!=ids[neighbor(p)]]
        if options:
            k=min(options,key=lambda j:hash64((int(feed)<<32)^int(j+257*p)))
            pairs.append((2**(-t/32),typ[t]!=typ[p],neighbor(p),neighbor(k)))
    # Both zero-index tokens have identical token observations within matching type/source/category.
    # Only the raw hidden-ID relation distinguishes linking p from linking k.
    mu=np.mean(list(sims.values()))
    for arm in range(2):
        if not pairs:continue
        v=np.array([sim(p[2+arm])-mu for p in pairs])
        w=np.array([p[0] for p in pairs]);sw=np.array([p[1] for p in pairs])
        z[12+3*arm:15+3*arm]=[w@v/(1+w.sum()),v.max()*w.sum()/(1+w.sum()),w[sw]@v[sw]/(1+w[sw].sum())]
    return z,len(pairs)


def main():
    p=np.load(CAND/'groups.npz');h=np.load(WORK/'history.npz')
    ids,idx,cat,typ,source=[h[k] for k in ('id','idx','cat','type','source')]
    q,c,f,off=(p[k] for k in ('idx','cat','f','offset'));i=p['i'];vec=vectors('val')
    s=np.load(WORK/'scores.npy',mmap_mode='r');rng=np.random.default_rng(184022)
    masks=[np.ones(len(s),bool),(abs(s[:,5])+abs(s[:,6])>0),np.max(abs(s[:,12:15]-s[:,15:18]),axis=1)>1e-7,q<0]
    feeds=set();nn=0;maxerr=np.zeros(18);links=0;occurred=0
    for mask in masks:
        for k in rng.choice(np.flatnonzero(mask),min(mask.sum(),36),replace=False):
            row=int(np.searchsorted(off,k,side='right')-1);n=h['len'][row]
            attrs=[v[row,:n] for v in (ids,idx,cat,typ,source)]
            z,nlinks=reference(q[k],c[k],f[k],*attrs,vec)
            np.testing.assert_allclose(s[k],z,atol=1.5e-6,rtol=2e-5)
            maxerr=np.maximum(maxerr,abs(s[k]-z));nn+=1;feeds.add(row);links+=nlinks
            occurred+=int(np.any(np.isin(i[off[row]:off[row+1]],ids[row,:n][idx[row,:n]<0])))
    save('replay',dict(rows=nn,feeds=len(feeds),matched_pairs_in_sample=links,max_abs_error=maxerr.tolist(),sample_rows_with_any_candidate_matching_hidden_id=occurred))
if __name__=='__main__':main()

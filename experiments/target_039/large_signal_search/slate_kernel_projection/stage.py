"""Compute an exact, regularized kernel expansion in each complete, original slate."""
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from ..market.graph import RAW_VAL, embeddings

HERE = Path(__file__).resolve().parent
WORK = Path('/tmp/avito-slate-kernel-projection')
ARCHIVE = Path('/tmp/avito-metric-policy/data.npz')
VAL = Path('/tmp/avito-forecast-state-full/val.npz')
CHANNELS = ['recent4', 'half32', 'full256', 'user']
COMMON = [name+'_'+c for name in ('cos','mean') for c in CHANNELS] + [
    'density','max_cos_other','category_share','history_share','valid','history_valid','recent_valid','user_valid']
CONDITIONAL = [name+'_'+c for name in ('coef','residual','coef_x_density','residual_x_density') for c in CHANNELS]


def save(name, value):
    t=HERE/(name+'.partial')
    t.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    os.replace(t,HERE/(name+'.json'))


def unit(x):
    x=np.asarray(x,dtype='f4')
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.)


def permute(cats,density,items,feed):
    """Derangement in disjoint local-density strata, with exact category matching."""
    h=(items.astype('u8') + np.uint64(int(feed)*2654435761)+np.uint64(9047911))
    h^=h>>np.uint64(30);h*=np.uint64(0xbf58476d1ce4e5b9)
    h^=h>>np.uint64(27);h*=np.uint64(0x94d049bb133111eb)
    h^=h>>np.uint64(31)
    p=np.arange(len(items))
    for cat in np.unique(cats):
        ix=np.flatnonzero(cats==cat)
        if len(ix)<2:continue
        ix=ix[np.lexsort((items[ix],density[ix]))]
        for block in np.array_split(ix,max(1,(len(ix)+7)//8)):
            ii=block[np.argsort(h[block],kind='stable')]
            p[ii]=np.roll(ii,1)
    return p


def groups(cos,cats,items,rank):
    """Greedy disjoint competitors. Ordering uses no labels, and only real candidates."""
    n=len(rank)
    agap=np.abs(rank[:,None]-rank)
    u,v=np.nonzero(np.triu((cos>=.85)&(cats[:,None]==cats)&(agap<=10),1))
    if not len(u):return []
    order=np.lexsort((np.maximum(items[u],items[v]),np.minimum(items[u],items[v]),agap[u,v],-cos[u,v]))
    taken=np.zeros(n,bool);out=[]
    for j in order:
        a,b=u[j],v[j]
        if not(taken[a] or taken[b]):
            out.append((a,b));taken[a]=taken[b]=True
    return out


def rows_for_feed(d,table,j,base,canonical):
    a,b=d['offset'][j:j+2];n=b-a
    hi=d['hist_idx'][j,:d['hist_n'][j]]
    hc=d['hcat'][j,:len(hi)]
    c=unit(table[np.maximum(d['cand_idx'][a:b],0)])
    c[d['cand_idx'][a:b]<0]=0
    ok=np.flatnonzero((c*c).sum(1)>.5);m=len(ok)
    x=np.zeros((n,len(COMMON)+2*len(CONDITIONAL)),dtype='f4')
    if not m:return x,[],[0,0,0,0,0]
    c=c[ok];cat=d['cat'][a:b][ok];item=d['item'][a:b][ok]
    sim=np.clip(c@c.T,-1,1);np.fill_diagonal(sim,1.)
    K=np.exp((sim.astype('f8')-1)*5)
    den=K.mean(1)
    allcounts=np.bincount(d['cat'][a:b].astype('i4').clip(0,127),minlength=128)
    cc=cat.clip(0,127).astype('i4')
    h=unit(table[np.maximum(hi,0)]);h[hi<0]=0
    gain=np.flatnonzero(np.sum(h*h,axis=1)>.5)
    active=np.zeros(4,bool);cos=np.zeros((m,4),'f8');mu=np.zeros_like(cos)
    if len(gain):
        short=(gain<4).astype('f8')
        weights=np.column_stack((short,np.exp2(-gain/32),np.ones(len(gain))))
        active[:3]=np.sum(weights,axis=0)>0
        weights/=np.sum(weights,axis=0).clip(1e-20)
        simh=(c@h[gain].T).astype('f8')
        cos[:,:3]=simh@weights
        mu[:,:3]=np.exp((simh-1)*5)@weights
    u=unit(d['user'][j])
    if u@u>.5:
        active[3]=True
        cos[:,3]=c@u
        mu[:,3]=np.exp((cos[:,3]-1)*5)
    sim_no_self=sim.copy();np.fill_diagonal(sim_no_self,-1)
    history_share=np.bincount(hc.clip(0,127).astype('i4'),minlength=128)/max(1,len(hc))
    common=np.column_stack((cos,mu,den,sim_no_self.max(1).clip(-1,1),
           allcounts[cc]/n,history_share[cc],np.ones(m),np.full(m,len(gain)>0),
           np.full(m,active[0]),np.full(m,active[3])))
    x[ok,:len(COMMON)]=common
    mscore=(mu-den[:,None])*active
    perm=permute(cat,den,item,int(d['feed'][j]))
    assert np.all(cat==cat[perm]) and len(np.unique(perm))==m
    if m>1:
        reg=K.copy();reg.flat[::m+1]+=.2
        inv=cho_solve(cho_factor(reg,lower=True,overwrite_a=True,check_finite=False),np.eye(m),check_finite=False)
        one=inv.sum(1);Q=inv-np.outer(one,one)/one.sum()
        assert Q.diagonal().min()>0
        true=Q@mscore
        z=np.empty_like(mscore);z[perm]=mscore
        wrong=(Q@z)[perm]
        for ii,(alpha,diag) in enumerate([(true,Q.diagonal()),(wrong,Q.diagonal()[perm])]):
            resid=alpha/diag[:,None]
            w=np.column_stack([alpha,resid,alpha*den[:,None],resid*den[:,None]])
            left=len(COMMON)+ii*len(CONDITIONAL)
            x[ok,left:left+len(CONDITIONAL)]=w
    pair=[]
    if base is not None:
        ci=canonical[a:b][ok]
        all_rows=canonical[a:b]
        order=np.lexsort((d['item'][a:b],-base[all_rows]))
        rank=np.empty(n,'i4');rank[order]=np.arange(n)
        for i,k in groups(sim,cat,item,rank[ok]):
            pair.append((int(ci[i]),int(ci[k])))
    moved=perm!=np.arange(m)
    return x,pair,[m,int(moved.sum()),float(abs(den-den[perm]).sum()),float(den.sum()),int(m>1)]


def stage_val():
    WORK.mkdir(exist_ok=True)
    with np.load(VAL) as z:
        d={k:z[k] for k in ('offset','hist_idx','hcat','hist_n','cand_idx','cat','item','feed','user','target')}
    with np.load(ARCHIVE) as z:
        base=z['b']; f=z['f'];item=z['i'];y=z['y']
    ff=np.repeat(d['feed'],np.diff(d['offset']))
    order=np.lexsort((d['item'],ff))
    for a,b in [(f,ff),(item,d['item']),(y,d['target'])]:np.testing.assert_array_equal(a,b[order])
    canonical=np.empty(len(order),'i4');canonical[order]=np.arange(len(order),dtype='i4')
    table=embeddings(RAW_VAL)
    path=WORK/'val-writing.npy'
    scores=np.lib.format.open_memmap(path,mode='w+',dtype='f4',shape=(len(f),len(COMMON)+2*len(CONDITIONAL)))
    pairs=[];stats=np.zeros(5,'f8')
    with ThreadPoolExecutor(max_workers=3) as pool:
        for lo in range(0,len(d['feed']),256):
            js=range(lo,min(lo+256,len(d['feed'])))
            for j,(x,p,s) in zip(js,pool.map(lambda i:rows_for_feed(d,table,i,base,canonical),js)):
                scores[canonical[d['offset'][j]:d['offset'][j+1]]]=x
                pairs.extend(p);stats+=s
            if lo%3072==0:print('feeds',lo,flush=True)
    scores.flush();del scores;os.replace(path,WORK/'val.npy')
    pq=np.array(pairs,'i4');np.save(WORK/'pairs.npy',pq)
    assert len(np.unique(pq))==pq.size and np.all(f[pq[:,0]]==f[pq[:,1]])
    save('stage',dict(slates=len(d['feed']),candidates=len(f),valid=int(stats[0]),permuted=int(stats[1]),
         mean_absolute_density_difference=float(stats[2]/stats[0]),original_mean_density=float(stats[3]/stats[0]),
         multisupport_slates=int(stats[4]),pairs=len(pq),common=COMMON,conditional=CONDITIONAL,
         protocol_sha256=hashlib.sha256((HERE/'protocol.md').read_bytes()).hexdigest()))


if __name__=='__main__':
    stage_val()

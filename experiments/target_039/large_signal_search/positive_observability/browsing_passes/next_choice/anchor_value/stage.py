"""Held-source conditional head read out once per possible anchor, excluding its own candidate row."""
import ctypes
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.special import softmax

from ..data import ARCHIVE,WORK as SOURCE,Shard,candidate,parts,vectors,relations
from ..infer import NC,replacements


HERE=Path(__file__).resolve().parent
WORK=SOURCE/'anchor-value'
ARMS=('real','sham','wrong')
COLS=('mean_logit','log_mean_evidence','log_public_evidence','best','best3','corr_public',
      'kl_to_base','normalized_entropy','max_conditional_probability','conditional_top5_base_mass')


def write(name,d):
    (HERE/(name+'.json')).write_text(json.dumps(d,indent=2,allow_nan=False,default=lambda v:v.item())+'\n')


def static(base,p,rank):
    n=len(base)
    if n==1:return np.zeros((1,12),'f4')
    m=n-1; logn=np.log1p(n);tot=1-p
    pct=rank/m;mean=(base.sum()-base)/m
    order=np.argsort(rank)
    high=np.where(rank==0,base[order[1]],base[order[0]])
    entropy=np.log(tot)-(np.sum(p*np.log(p))-p*np.log(p))/tot
    top6=p[order[:min(6,n)]].sum()
    tail=p[order[5]] if n>5 else 0.
    top5=(top6-np.where(rank<5,p,tail))/tot
    if n<=5:top5[:]=1
    delta=base-mean
    return np.column_stack((np.full(n,logn),np.full(n,logn**2),base,delta,base-high,pct,pct**2,
              mean,entropy/np.maximum(1,np.log(m)),top5,delta*logn,pct*logn)).astype('f4')


def direct(v,p,base,rank,a):
    keep=(np.arange(len(p))!=a);v=v[keep].astype('f8');q=p[keep];q=q/q.sum()
    h=np.exp(v);z=q@h;w=q*h/z; x=base[keep]; rec=min(3,len(v))
    den=np.sqrt(np.var(v)*np.var(x))
    order=np.argsort(rank[keep]);ent=-w@np.log(w)
    return (v.mean(),np.log(h.mean()),np.log(z),v.max(),np.sort(v)[-rec:].mean(),
            np.mean((v-v.mean())*(x-x.mean()))/max(den,1e-10),w@v-np.log(z),ent/max(1,np.log(len(v))),w.max(),w[order[:5]].sum())


def main():
    WORK.mkdir(exist_ok=True)
    so=WORK/'summarize.so'
    subprocess.run(['g++','-O3','-march=native','-std=c++17','-shared','-fPIC',str(HERE/'summarize.cpp'),'-o',str(so)],check=True)
    run=ctypes.CDLL(str(so)).summarize; run.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*12;run.restype=None
    d=np.load(ARCHIVE);i,b,f,off=[d[k] for k in ('i','b','f','off')];keys=f[off[:-1]]
    model=dict(np.load(SOURCE/'model.npz'));pars=[np.ascontiguousarray([model[a+'_'+k][NC:] for a in ('real','sham')]) for k in ('center','scale','coef')]
    banks=vectors('val')
    out={k:np.lib.format.open_memmap(WORK/(k+'.npy'),mode='w+',shape=(len(f),12 if k=='static' else len(COLS)),dtype='f4') for k in (*ARMS,'static')}
    probe=set(np.random.default_rng(404137).choice(len(keys),32,replace=False)); maxdiff=np.zeros(10);verified=0;seen=np.zeros(len(keys),bool)
    for part in parts('val'):
        sh=Shard('val',part)
        for g,fid in enumerate(sh.feed):
            z=np.searchsorted(keys,fid);rr=slice(off[z],off[z+1]);base=b[rr].astype('f8');n=len(base)
            assert keys[z]==fid and not seen[z];seen[z]=True
            ids=i[rr];ss=np.argsort(sh.iid[sh.offset[g]:sh.offset[g+1]],kind='stable')
            np.testing.assert_array_equal(sh.iid[sh.offset[g]+ss],ids)
            if n<2:continue
            c=candidate(sh,g,ss,banks);p=softmax(base);order=np.lexsort((ids,-base))
            rank=np.empty(n,'i4');rank[order]=np.arange(n);alt=replacements(np.arange(n),c['cat'],base,ids)
            out['static'][rr]=static(base,p,rank)
            args=[np.ascontiguousarray(a,dtype=t) for a,t in ((c['u']@c['u'].T,'f4'),(c['cat'],'i4'),(c['pct'],'f4'),
                  (c['user'],'f4'),(c['share'],'f4'),(p,'f8'),(rank,'i4'),(alt,'i4'))]
            yy=np.zeros((len(ARMS),n,len(COLS)),'f4')
            run(n,*[a.ctypes.data for a in [*args,*pars,yy]])
            for k,v in zip(ARMS,yy):out[k][rr]=v
            if z in probe:
                for a in np.unique([0,n//2,n-1]):
                    for k,arm in enumerate(('real','sham','real')):
                        row=relations(c,[a if k<2 else alt[a]])[0]
                        if k==2:row[alt[a]]=relations(c,[a])[0,alt[a]]
                        raw=np.clip((row-model[arm+'_center'][NC:])/model[arm+'_scale'][NC:],-6,6)@model[arm+'_coef'][NC:]
                        expect=direct(raw,p,base,rank,a);maxdiff=np.maximum(maxdiff,np.abs(expect-yy[k,a]));verified+=1
        if (part+1)%16==0:print('shards',part+1,flush=True)
    assert seen.all() and all(np.isfinite(v).all() for v in out.values())
    for arr in out.values():arr.flush()
    assert maxdiff.max()<1e-4,(maxdiff,)
    write('staging',dict(menus=len(keys),rows=len(b),columns=COLS,formula_comparisons=verified,max_abs_per_feature=maxdiff.tolist()))
if __name__=='__main__':main()

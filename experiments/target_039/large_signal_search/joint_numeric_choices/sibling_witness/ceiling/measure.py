"""Exact signed/positive per-feed shift ceilings vs rank-decile-matched available placebo."""
import ctypes
import json
from pathlib import Path
import subprocess

import numpy as np
import polars as pl

from ....exact_covisits.recent.evaluate import arrays
from ....exact_covisits.recent.headroom.measure import sweep
from ....supervised_item_identity.trajectory_choice.data import load
from ....sequential_transducer.context_readout.fit import make_baseline
from ....target_guided_updates.evaluate import FIT_END,TUNE_END,components,assess,official_scorer

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-sibling-witness-ceiling')
N=32
SEEDS=np.random.default_rng(820611).choice(100000000,size=N,replace=False).tolist()


def library():
    WORK.mkdir(exist_ok=True);src=HERE/'oracle.cpp';dst=WORK/'oracle.so'
    subprocess.run(['g++','-O3','-std=c++17','-fopenmp','-fPIC','-shared',str(src),'-o',str(dst)],check=True)
    lib=ctypes.CDLL(str(dst));lib.measure.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*6;lib.measure.restype=None
    return lib


def memberships(split):
    z=load(split);keys,old,recent=arrays(split)
    np.testing.assert_array_equal(keys['feed_id'],z['feed']);np.testing.assert_array_equal(keys['item_id'],z['item'])
    witness=old|recent;ncat=int(z['cat'].max())+1;cat=z['cat'].astype('i4');assert cat.min()>=0
    key=z['ctx']*ncat+cat
    counts=np.bincount(key[witness],minlength=(len(z['feed_key'])*ncat)).astype('i4')
    r=(~witness)&(counts[key]>0)
    assert not (r&witness).any()
    return z,witness,r


def coverage(f,w,r,y=None):
    st,n=components(f);cnt=np.add.reduceat(r.astype('i4'),st);anchor=np.add.reduceat(w.astype('i4'),st)
    out={}
    for name,mask in [('all',n>0),('up_to_50',n<=50),('51_to_119',(n>50)&(n<120)),('120plus',n>=120)]:
        rows=np.repeat(mask,n);used=int(r[rows].sum());total=int(rows.sum())
        out[name]=dict(feeds=int(mask.sum()),candidates=total,exact_witness_candidates=int(w[rows].sum()),
           feeds_with_direct_witness=int(((anchor>0)&mask).sum()),recipient_candidates=used,recipient_fraction=used/total,
           feeds_with_recipient=int(((cnt>0)&mask).sum()),feeds_with_mixed_membership=int(((cnt>0)&(cnt<n)&mask).sum()))
        if y is not None:
            pos=y>0;covered=pos&r;per=np.add.reduceat(covered.astype('i4'),st)
            out[name].update(positives=int(pos[rows].sum()),recipient_positives=int(covered[rows].sum()),
                recipient_positive_fraction=float(covered[rows].sum()/pos[rows].sum()),feeds_with_recipient_positive=int(((per>0)&mask).sum()))
    return out


def native(fn,off,i,b,y,w):
    a=np.ascontiguousarray(w,dtype='u1');out=np.empty((len(off)-1,4),'f8')
    args=[off,i,b,y,a,out];assert all(x.flags.c_contiguous for x in args)
    fn.measure(len(out),*[x.ctypes.data for x in args])
    return out


def checked_subsets(z):
    # Independent literal offsets, including equality and both sides, across short
    # slates. No algorithmic assumptions about ties or label ordering.
    s,y,i,w=z
    g=np.unique((s[~w,None]-s[w][None,:]).ravel()) if w.any() and (~w).any() else np.empty(0)
    if len(g):
        offsets=np.unique(np.r_[g[0]-1,g,(g[:-1]+g[1:])*.5,g[-1]+1,0.,-1e-8,1e-8])
    else:offsets=np.array([0.])
    discount=1/np.log2(np.arange(len(s))+2);norm=discount[:y.sum()].sum()
    values=np.array([discount@y[np.lexsort((i,y,-(s+t*w)))]/norm for t in offsets]) if norm>0 else np.ones(len(offsets))
    return np.array([values[offsets==0][0],values.max(),values[offsets>=0].max(),values[offsets<=0].max()])


def wave(fn,feed,item,b,y,w,r):
    st,n=components(feed);off=np.r_[st,len(feed)].astype('i4');m=len(st)
    item=item.astype('i4');b=b.astype('f4');y=y.astype('i1')
    real=native(fn,off,item,b,y,r)
    ref=assess(b,feed,item,y,official_scorer());np.testing.assert_allclose(real[:,0],ref['ndcg'],atol=3e-14,rtol=0)
    rng=np.random.default_rng(122319)
    checks=np.sort(rng.choice(m,100,replace=False));small=np.flatnonzero((n<22)&(n>=5));short=rng.choice(small,min(60,len(small)),replace=False)
    for h in checks:
        ix=slice(off[h],off[h+1]);val=sweep(b[ix].astype('f8'),y[ix],item[ix],r[ix])[0]
        np.testing.assert_allclose(real[h,1],val,atol=3e-12,rtol=0)
    for h in short:
        sl=slice(off[h],off[h+1]);np.testing.assert_allclose(real[h],checked_subsets((b[sl].astype('f8'),y[sl],item[sl],r[sl])),atol=3e-12,rtol=0)
    order=np.lexsort((item,-b,feed));rank=np.empty(len(b),'i4');rank[order]=np.arange(len(b))-np.repeat(st,n)
    decile=10*rank//np.repeat(n,n);ctx=np.repeat(np.arange(m,dtype='i4'),n);stratum=10*ctx+decile
    avail=np.flatnonzero(~w);sub=stratum[avail]
    cardinality=np.bincount(stratum[r],minlength=10*m);c=np.bincount(sub,minlength=10*m)
    starts=c.cumsum()-c;control=[];panel={}
    big=np.ones(m,dtype=bool)  # Include feeds without any eligible recipients.
    segments={'all':big,'up_to_50':n<=50,'51_to_119':(n>50)&(n<120),'120plus':n>=120}
    for name,mask in segments.items():
        v=(real[:,1:]-real[:,[0]])[mask]
        panel[name]=dict(absolute_incumbent_ndcg=float(real[mask,0].mean()),real=v.mean(0).tolist(),
                         real_helped=(v>1e-12).sum(0).tolist(),placebo_samples=[])
    for seed in SEEDS:
        rng=np.random.default_rng(seed);ordr=np.lexsort((rng.random(len(avail)),sub));bucket=sub[ordr]
        take=(np.arange(len(avail))-starts[bucket])<cardinality[bucket]
        fake=np.zeros(len(w),bool);fake[avail[ordr[take]]]=True
        np.testing.assert_array_equal(np.bincount(stratum[fake],minlength=10*m),cardinality)
        assert not (fake&w).any()
        z=native(fn,off,item,b,y,fake)
        val=(z[:,1:]-z[:,[0]])
        for name,mask in segments.items():panel[name]['placebo_samples'].append(val[mask].mean(0).tolist())
        control.append(dict(seed=int(seed),recipients=int(fake.sum()),positives=int((fake&(y>0)).sum()),
                 kept_actual_recipients=int((fake&r).sum()),gains=val.mean(0).tolist()))
    for name,v in panel.items():
        x=np.array(v.pop('placebo_samples'))
        v.update(placebo_mean=x.mean(0).tolist(),placebo_min=x.min(0).tolist(),placebo_max=x.max(0).tolist(),
              actual_minus_placebo=(np.array(v['real'])-x.mean(0)).tolist())
    return dict(coverage=coverage(feed,w,r,y),panels=panel,permutation=control,
                replay=dict(official_baseline=True,signed_sweeps=len(checks),signed_and_one_sided_brute=len(short)))


def main():
    fn=library();d,b,_,_=make_baseline();z,w,r=memberships('val');f,i,y,t=(d[k] for k in ('f','i','y','t'))
    np.testing.assert_array_equal(f,z['feed']);np.testing.assert_array_equal(i,z['item'])
    out={}
    for name,mask in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        out[name]=wave(fn,f[mask],i[mask],b[mask],y[mask],w[mask],r[mask])
        print(name,out[name]['coverage']['all'],out[name]['panels']['all'],flush=True)
    test,tw,tr=memberships('test');cov=coverage(test['feed'],tw,tr)
    result=dict(columns=['unrestricted common shift','nonnegative common shift','nonpositive common shift'],
                definition='No old or recent witness on the recipient; any old or recent witness among other candidates in its category.',
                control='Within each feed and base-rank decile, uniformly sample the same count without replacement only among eligible rows lacking either direct witness. Base-rank ties resolved by raw item ID; ceiling ranking uses pessimistic label ties.',seeds=SEEDS,waves=out,test=cov)
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print('test',cov['all'],flush=True)


if __name__=='__main__':main()

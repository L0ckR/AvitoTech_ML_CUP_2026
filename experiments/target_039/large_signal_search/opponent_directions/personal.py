"""Within-exact-listing covariance isolates the past buyer from the matched alternatives."""
import ctypes
import json
import subprocess

import numpy as np
import polars as pl

from .source import HERE,WORK,RAW_TRAIN,embeddings,SOURCE,CUT
from .evaluate import loc,new_opponents,unit,DATA,STAGE,official


def inverse(v):
    out=np.zeros(len(v),'f4')
    for start in range(0,len(v),16384):
        x=v[start:start+16384].astype('f4')
        n=np.sqrt(np.einsum('ij,ij->i',x,x))
        np.divide(1.,n,out=out[start:start+len(x)],where=n>0)
    return out


def lookup(x,bank,buyer_valid):
    x=x[buyer_valid[x[:,0]]]
    # Stable permutation across each item, matched exactly to its previously observed buyers.
    order=np.lexsort((x[:,0],x[:,1]))
    x=x[order]
    ids,count=np.unique(x[:,1],return_counts=True)
    ok=count>=2
    x=x[np.repeat(ok,count)]
    ids=ids[ok];count=count[ok].astype('i4')
    off=np.r_[0,np.cumsum(count)].astype('i4')
    # Scramble order locally before shifting one step, guaranteeing zero fixed points.
    rng=np.random.default_rng(14225)
    groups=np.repeat(np.arange(len(ids)),count)
    ranks=np.lexsort((rng.random(len(groups)),groups))
    shuffled=ranks[np.arange(len(x))-1]
    shuffled[off[:-1]]=ranks[off[1:]-1]
    perm=np.empty_like(ranks);perm[ranks]=shuffled
    assert np.all(x[perm,0]!=x[:,0]) and np.array_equal(x[perm,1],x[:,1])
    delta=np.empty((len(x),128),'f4')
    for start in range(0,len(x),16384):
        t=x[start:start+16384]
        delta[start:start+len(t)]=unit(bank,t[:,5])-unit(bank,t[:,6])
    return ids,count,off,np.ascontiguousarray(x[:,0]),np.ascontiguousarray(x[perm,0]),delta


def native():
    so=WORK/'personal.so'
    subprocess.run(['g++','-O3','-march=native','-shared','-fPIC',str(HERE/'personal.cpp'),'-o',str(so)],check=True)
    c=ctypes.CDLL(str(so))
    c.current.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*10;c.current.restype=None
    c.evaluate.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*12;c.evaluate.restype=None
    return c


def compute(c,nodes,who,q,users,inv,dataset,srcbuyer,srcinv):
    _,_,off,docs,shdocs,delta=dataset
    out=np.zeros((len(nodes),2),'f4')
    arrays=(nodes,who,q,users,inv,off,docs,shdocs,delta,srcbuyer,srcinv,out)
    assert all(x.flags.c_contiguous for x in arrays)
    c.evaluate(len(nodes),*[x.ctypes.data for x in arrays])
    out[np.abs(out)<1e-10]=0
    return out


def source_held(c,x,early,bank,buyer,inv):
    dataset=lookup(x[early],bank,inv>0)
    rows=x[~early]
    nodes=loc(dataset[0],rows[:,1])
    keep=(nodes>=0)&(inv[rows[:,0]]>0)&new_opponents(x[early],rows)
    h=rows[:,1].astype('uint64')*np.uint64(11400714819323198485)
    rr=np.where(keep)[0]
    order=rr[np.lexsort((h[rr],rows[rr,0]))]
    chosen=order[np.r_[True,np.diff(rows[order,0])!=0]]
    q=unit(bank,rows[chosen,5])-unit(bank,rows[chosen,6])
    p=compute(c,nodes[chosen],np.ascontiguousarray(rows[chosen,0]),q,buyer,inv,dataset,buyer,inv)
    correct=(p>0)+.5*(p==0)
    return dict(comparisons=len(rr),buyers=len(chosen),wins=(p>0).sum(0).tolist(),ties=(p==0).sum(0).tolist(),accuracy=correct.mean(0).tolist(),
                true_better=int((correct[:,0]>correct[:,1]).sum()),true_worse=int((correct[:,0]<correct[:,1]).sum()))


def val(c,x,bank,buyer,inv,z):
    dataset=lookup(x,bank,inv>0)
    ids,count=dataset[:2]
    f,i,off,b=(z[k] for k in ('f','i','off','b'))
    def load(k):return np.load(STAGE/'val'/(k+'.npy'),mmap_mode='r')
    assert np.array_equal(load('feed'),f) and np.array_equal(load('item'),i)
    ids_per_row=loc(ids,i);v=load('cvec');users=load('user');ctx=load('ctx')
    vu=inverse(users);vv=inverse(v)
    keep=np.where((ids_per_row>=0)&(vu[ctx]>0)&(vv>0))[0].astype('i4')
    group=np.searchsorted(off[1:],keep,'right').astype('i4')
    order=np.lexsort((i,-b,f)).astype('i4')
    q=np.zeros((len(keep),128),'f4');n=np.zeros(len(keep),'i4')
    aa=(keep,group,off,order,i,load('cat'),v,vv,q,n)
    c.current(len(keep),*[a.ctypes.data for a in aa])
    u=n>0
    p=compute(c,ids_per_row[keep[u]],np.ascontiguousarray(ctx[keep[u]]),q[u],users,vu,dataset,buyer,inv)
    vals=np.zeros((len(f),2),'f4');vals[keep[u]]=-p
    num=np.zeros(len(f),'i4');num[keep]=n
    cnt=np.zeros(len(f),'i4');cnt[keep]=count[ids_per_row[keep]]
    return official(z,vals,num,cnt,arms=('personal','owners_shuffled'),separate_scales=(0,))


def main():
    c=native();x=np.load(WORK/'triples.npy',mmap_mode='r')
    bank=embeddings(RAW_TRAIN);z=np.load(DATA)
    buyer=np.load(SOURCE/'buyers.npy',mmap_mode='r');inv=inverse(buyer)
    times=pl.read_parquet(SOURCE/'roster.parquet').sort('doc')['timestamp'].to_numpy()
    assert times.max()<z['t'].min()
    held=source_held(c,x,times[x[:,0]]<CUT,bank,buyer,inv)
    print('held',held,flush=True)
    report=val(c,x,bank,buyer,inv,z)
    report['later_source']=held
    (HERE/'personal.json').write_text(json.dumps(report,indent=2)+'\n')
    for k,v in report['waves'].items(): print(k,v['supported'],v['oracle_all_supported'],v['oracle_deep_only'],v['personal_own']['delta'],v['owners_shuffled_own']['delta'])

if __name__=='__main__':main()

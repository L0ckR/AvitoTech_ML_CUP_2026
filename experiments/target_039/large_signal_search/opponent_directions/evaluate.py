"""Construct matched directional profiles, test transfer to unseen buyers and full official slates."""
import ctypes
import json
import subprocess

import numpy as np
import polars as pl

from .source import WORK,HERE,SOURCE,CUT,RAW_TRAIN,embeddings
from ..model_agreement.menu_router.evaluate import STAGE
from ..target_guided_updates.evaluate import assess, official_scorer
from ..model_agreement.library import DATA

SALT=3657327
GRID=(0.,1/32,1/16,1/8,1/4,.5,1.,2.)
ARMS=('real','swapped_outcome','other_item','frequency')


def loc(keys,values):
    a=np.minimum(np.searchsorted(keys,values),len(keys)-1)
    return np.where(keys[a]==values,a,-1).astype('i4')


def unit(bank,idx):
    v=bank[idx].astype('f4')
    return v/np.maximum(1.,np.sqrt(np.einsum('ij,ij->i',v,v)))[:,None]


def source_profiles(x,bank):
    ids,first,inv,counts=np.unique(x[:,1],return_index=True,return_inverse=True,return_counts=True)
    counts=counts.astype('i4')
    category=x[first,7]
    # Under orientation exchange all J comparisons from one source buyer are changed together.
    rng=np.random.default_rng(SALT)
    direction=(2*rng.integers(0,2,size=int(x[:,0].max())+1,dtype='i1')-1)
    signal=np.zeros((len(ids),128),'f4');sham=np.zeros_like(signal)
    for start in range(0,len(x),16384):
        end=min(len(x),start+16384)
        t=x[start:end]
        d=unit(bank,t[:,5])-unit(bank,t[:,6])
        np.add.at(signal,inv[start:end],d)
        np.add.at(sham,inv[start:end],d*direction[t[:,0],None])
    signal/=counts[:,None]+3;sham/=counts[:,None]+3
    # Exact category and count (or adjacent counts for rare tails). Rotate owners inside each category.
    perm=np.arange(len(ids),dtype='i4')
    for c in np.unique(category):
        k=np.flatnonzero(category==c)
        order=k[np.lexsort((rng.random(len(k)),counts[k]))]
        for gr in np.array_split(order,max(1,len(k)//24)):
            if len(gr)>1:
                pp=rng.permutation(gr)
                perm[pp]=np.roll(pp,1)
    return ids,counts,signal,sham,perm


def new_opponents(early,late):
    # Protect the within-J diagnostic from even a single previously observed W or M of the same J.
    def pair(j,k):
        return j.astype('i8')*1_000_000_000+k
    keys=np.unique(np.r_[pair(early[:,1],early[:,2]),pair(early[:,1],early[:,3])])
    return (loc(keys,pair(late[:,1],late[:,2]))<0) & (loc(keys,pair(late[:,1],late[:,3]))<0)


def held_source(x,early,bank):
    rows=x[~early]
    ids,counts,a,b,perm=source_profiles(x[early],bank)
    ii=loc(ids,rows[:,1])
    supported=ii>=0
    raw=np.zeros((len(rows),3),'f4')
    sel=np.flatnonzero(supported)
    for block in np.array_split(sel,max(1,len(sel)//16384)):
        rr=rows[block]; ix=ii[block]
        d=unit(bank,rr[:,5])-unit(bank,rr[:,6])
        for k,p in enumerate([a[ix],b[ix],a[perm[ix]]]):
            raw[block,k]=np.einsum('ij,ij->i',p,d)
    unrepeated=new_opponents(x[early],rows)
    # Each buyer is represented only once for the primary accuracy: choose its first J by a fixed ID hash.
    h=rows[:,1].astype('uint64')*np.uint64(11400714819323198485)
    def metric(s):
        ids=np.where(s)[0]
        if len(ids)==0:return {'rows':0}
        order=ids[np.lexsort((h[ids],rows[ids,0]))]
        keep=order[np.r_[True,np.diff(rows[order,0])!=0]]
        v=raw[keep]
        correctness=(v>0).astype('f8')+.5*(v==0)
        return dict(comparisons=len(ids),buyers=len(keep),wins=(v>0).sum(0).tolist(),ties=(v==0).sum(0).tolist(),
                    accuracy=correctness.mean(0).tolist(),
                    real_better_vs_controls=(correctness[:,:1]>correctness[:,1:]).sum(0).tolist(),
                    real_worse_vs_controls=(correctness[:,:1]<correctness[:,1:]).sum(0).tolist())
    return dict(labels=['true','swapped_outcome','other_item'],held_menus=len(np.unique(rows[:,0])),
                any_support=metric(supported),new_opponents=metric(supported&unrepeated),
                repeated_evidence_new_opponents=metric(supported&unrepeated&(counts[np.maximum(0,ii)]>=2)))


def apply_source(x,bank,z):
    ids,counts,a,b,perm=source_profiles(x,bank)
    st=STAGE/'val'
    def load(k): return np.load(st/(k+'.npy'),mmap_mode='r')
    f,i,base=(z[k] for k in ('f','i','b'))
    assert np.array_equal(f,load('feed')) and np.array_equal(i,load('item'))
    index=loc(ids,i)
    cvec=load('cvec');cat=load('cat')
    invnorm=np.zeros(len(f),'f4')
    for y in range(0,len(f),16384):
        v=cvec[y:y+16384].astype('f4')
        norm=np.sqrt(np.einsum('ij,ij->i',v,v))
        np.divide(1.,norm,out=invnorm[y:y+len(v)],where=norm>0)
    order=np.lexsort((i,-base,f)).astype('i4')
    off=z['off'].astype('i4')
    so=WORK/'serve.so';subprocess.run(['g++','-O3','-march=native','-shared','-fPIC',str(HERE/'triples.cpp'),'-o',str(so)],check=True)
    lib=ctypes.CDLL(str(so));lib.serve.restype=None
    vals=np.zeros((len(f),3),'f4');num=np.zeros(len(f),'i4')
    arr=[off,order,i,cat,cvec,invnorm,index,perm,a,b,vals,num]
    lib.serve.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*len(arr)
    lib.serve(len(off)-1,*[v.ctypes.data for v in arr])
    cnt=np.where(index>=0,counts[np.maximum(0,index)],0)
    vals=np.column_stack((vals,np.where(num>0,-np.log1p(cnt),0))).astype('f4')
    return vals,num,cnt


def official(z,vals,num,cnt,arms=ARMS,separate_scales=(0,3)):
    f,i,y,base,off=(z[k] for k in ('f','i','y','b','off'))
    n=np.diff(off)
    rows={k:np.repeat(z[k],n) for k in ('fit','cal','early','late')}
    full=assess(base,f,i,y)
    r=full['rank']
    support=num>0
    assert np.isfinite(vals).all()
    grouped=base-np.repeat(np.add.reduceat(base.astype('f8'),off[:-1])/n,n)
    unit_b=np.sqrt(np.mean(grouped[rows['fit']]**2))
    scales=np.ones(len(arms))
    for k in separate_scales:
        x=vals[rows['fit'] & (vals[:,k]!=0),k]
        scales[k]=unit_b / np.sqrt(np.mean(x.astype('f8')**2))
    for k in range(len(arms)):
        if k not in separate_scales: scales[k]=scales[0]
    vals*=scales[None,:]
    report=dict(scale=scales.tolist(),calibration={},waves={})
    weights=[]
    for col,arm in enumerate(arms):
        w=rows['cal']
        metrics=[float(assess((base[w].astype('f8')+dose*vals[w,col]).astype('f4'),f[w],i[w],y[w])['ndcg'].mean()) for dose in GRID]
        weight=GRID[int(np.argmax(metrics))]
        report['calibration'][arm]=dict(weight=weight,ndcg=metrics)
        weights.append(weight)
    judge=official_scorer()
    for name,w in rows.items():
        bf,ii,yy,bb=f[w],i[w],y[w],base[w]
        baseline=assess(bb,bf,ii,yy)
        supp=support[w]
        def change(a):
            d=a['ndcg']-baseline['ndcg']
            return dict(ndcg=float(a['ndcg'].mean()),delta=float(np.mean(d)),good=int((d>1e-12).sum()),bad=int((d< -1e-12).sum()),
                        top1_fixed=int((yy[a['top']]>yy[baseline['top']]).sum()),top1_lost=int((yy[a['top']]<yy[baseline['top']]).sum()),
                        deep_to_top10=int(((yy==1)&(baseline['rank']>30)&(a['rank']<=10)).sum()),
                        top10_to_deep=int(((yy==1)&(baseline['rank']<=10)&(a['rank']>30)).sum()))
        def oracle(mask):
            score=np.where(mask&(yy==0),bb.min()-1,bb)
            return change(assess(score,bf,ii,yy))['delta']
        block=dict(feeds=len(baseline['top']),rows=len(ii),base=float(baseline['ndcg'].mean()),supported=int(supp.sum()),
            supported_pos=int((supp&(yy==1)).sum()),positives=int(yy.sum()),at_least_two=int((supp&(cnt[w]>=2)).sum()),
            positive_at_least_two=int((supp&(yy==1)&(cnt[w]>=2)).sum()),deep_positive_support=int((supp&(yy==1)&(r[w]>30)).sum()),
            deep_positives=int(((yy==1)&(r[w]>30)).sum()),oracle_all_supported=oracle(supp),oracle_deep_only=oracle(supp&(r[w]>30)))
        for j,arm in enumerate(arms):
            mask_cols=vals[w,j]
            for key,weight in [('own',weights[j]),('real',weights[0]),('unit',1.)]:
                p=(bb.astype('f8')+weight*mask_cols).astype('f4')
                a=assess(p,bf,ii,yy,judge if name in ('early','late') and j==0 and key=='own' else None)
                block[arm+'_'+key]=change(a)
        report['waves'][name]=block
    return report


def main():
    x=np.load(WORK/'triples.npy',mmap_mode='r')
    bank=embeddings(RAW_TRAIN);z=np.load(DATA)
    ro=pl.read_parquet(SOURCE/'roster.parquet').sort('doc')
    times=ro['timestamp'].to_numpy()
    assert times.max()<z['t'].min()
    early=times[x[:,0]]<CUT
    held=held_source(x,early,bank)
    print('source',held,flush=True)
    vals,num,cnt=apply_source(x,bank,z)
    report=official(z,vals,num,cnt)
    report['later_source']=held
    report['candidate_rows']=len(vals);report['source_last']=int(times.max()); report['first_val']=int(z['t'].min())
    (HERE/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    for k,v in report['waves'].items():
        print(k,v['supported'],v['oracle_all_supported'],v['oracle_deep_only'],[(a,v[a+'_own']['delta'],v[a+'_real']['delta']) for a in ARMS],flush=True)


if __name__=='__main__': main()

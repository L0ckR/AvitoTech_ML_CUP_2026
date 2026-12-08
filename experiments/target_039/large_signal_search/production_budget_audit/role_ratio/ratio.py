"""Item cross-fitted prior intensity, degree-preserving placebo and disjoint-panel replay."""
import json
import warnings
import numpy as np
from scipy.stats import rankdata
from ..stage import WORK as RAW
from .stage import WORK,HERE,save

def bands(v):
    return np.where(v<=8,v,9+np.floor(np.log2(np.maximum(v,1)/9))).astype('i4').clip(min=0,max=31)

def fields(p):
    cc=p['category'].astype('i4')
    fb=[]
    for key in ('f4','f5'):
        v=p[key];q=np.zeros(len(v),'i4')
        for c in np.unique(cc):
            rows=np.flatnonzero((cc==c)&np.isfinite(v))
            if len(rows):q[rows]=np.searchsorted(np.quantile(v[rows],[.25,.5,.75]),v[rows],side='right')+1
        fb.append(q)
    last=p['last'];lag=(int(last.max())-last.astype('i8'))/86400
    rec=np.where(last<=0,0,1+(lag>2).astype('i4')+(lag>7).astype('i4'))
    return cc,fb[0],fb[1],rec

def ratio(v,h,classes,fold,seed):
    v=np.asarray(v,dtype='f8');h=np.asarray(h,dtype='f8');cc,f4,f5,rec=classes
    mid=cc*32+bands(v)
    cells=((mid*5+f4)*5+f5)*4+rec
    lam=np.empty(len(h),'f8');ex=v+.5
    for o in range(4):
        train=fold!=o;test=~train;pr=float((h[train].sum()+1)/(ex[train].sum()+1))
        def group(tags,weight,prior):
            rows=tags[train];sz=int(tags.max())+1
            count=np.bincount(rows,minlength=sz)
            # Pseudocount in units of exposure; parent rates are by construction identical inside child.
            num=np.bincount(rows,weights=h[train],minlength=sz)
            den=np.bincount(rows,weights=ex[train],minlength=sz)
            return (num[tags]+weight*prior)/(den[tags]+weight)
        l=group(cc,256.,pr)
        l=group(mid,256.,l)
        l=group(cells,128.,l);lam[test]=np.maximum(l[test],1e-4)
    rng=np.random.default_rng(seed);order=rng.permutation(len(h));order=order[np.argsort(cells[order],kind='stable')]
    starts=np.r_[0,np.flatnonzero(np.diff(cells[order]))+1];n=np.diff(np.r_[starts,len(h)])
    shifts=np.repeat(np.maximum(1,n//2),n);offset=np.repeat(starts,n)
    dest=order[offset+(np.arange(len(order))-offset+shifts)%np.repeat(n,n)]
    perm=np.empty(len(h),'i4');perm[order]=dest
    assert np.array_equal(cells,cells[perm]) and np.all(np.sort(perm)==np.arange(len(perm)))
    def calc(H):
        score=np.log((H+4*lam)/(ex+4))-np.log(lam)
        score[(H==0)&(v==0)]=0
        return score.astype('f4')
    return calc(h),calc(h[perm]),lam.astype('f4'),perm

def corr(a,b):
    x,y=np.asarray(a,dtype='f8'),np.asarray(b,dtype='f8')
    if len(x)<3 or min(np.std(x),np.std(y))<1e-12:return None
    return float(np.corrcoef(x,y)[0,1])

def main():
    p=np.load(WORK/'profile.npz',allow_pickle=False);ix=p['all_index'];terms=p['terms'];c=fields(p)
    # Independent, fixed per-ID folds. Hash before any role counts or target appear.
    fold=((terms.astype('u8')*np.uint64(11400714819323198485))>>np.uint64(62)).astype('i4')
    data={};receipt={}
    for n in (8,512):
        z=np.load(RAW/f'real{n}-counts.npz');h=z['history8_equivalent'][ix]*n/8;v=z['views'][ix]
        s,sh,lam,perm=ratio(v,h,c,fold,627391)
        tag=str(n);data.update({tag+'_ratio':s,tag+'_sham':sh,tag+'_h':h.astype('f4'),tag+'_v':v.astype('i4')})
        receipt[tag]=dict(observed=int(((v+h)>0).sum()),missing_both=int(((v+h)==0).sum()),H_values_moved=int((h[perm]!=h).sum()),
           IDs_replaced=int((perm!=np.arange(len(h))).sum()),peers_hold_same_actual_V=float(np.mean(v[perm]==v)),
           prior_q10_q50_q90=np.quantile(lam,[.1,.5,.9]).tolist())
    np.savez(WORK/'scores.npz',**data)
    save('intensity',receipt)
    v=p['panel_views'];h=p['panel_history'];real=[];sham=[]
    for j in range(8):
        r,s,_,_=ratio(v[j],h[j],c,fold,916174+j);real.append(r);sham.append(s)
    rows={}
    for threshold in (1,2):
        table=[]
        for a in range(8):
            for b in range(a+1,8):
                m=(v[a]>=threshold)&(v[b]>=threshold)
                x=real[a][m];yr=real[b][m];ys=sham[b][m]
                # Pairwise partial out shared, label-free expected variation from coarse source catalog type.
                cat,f4,f5,rec=c;cell=(((cat*5+f4)*5+f5)*4+rec)[m]
                ctr=np.bincount(cell)
                def residual(u):
                    return u-np.bincount(cell,weights=u)[cell]/ctr[cell]
                rank=rankdata(x);rr=rankdata(yr);rs=rankdata(ys)
                hi=(rank>len(rank)*.9)
                east=(rr>len(rr)*.9);sw=(rs>len(rs)*.9)
                table.append(dict(a=a,b=b,count=int(m.sum()),pearson=corr(x,yr),sham_pearson=corr(x,ys),
                   partial_pearson=corr(residual(x),residual(yr)),sham_partial_pearson=corr(residual(x),residual(ys)),
                   spearman=corr(rank,rr),sham_spearman=corr(rank,rs),next_top_decile_on_top=float(east[hi].mean()),
                   sham_next_top_decile_on_top=float(sw[hi].mean())))
        summary={k:float(np.mean([t[k] for t in table])) for k in table[0] if k not in ('a','b')}
        rows['min_views_'+str(threshold)]=dict(mean_over_28_pairs=summary,panels=table)
    save('replicability',rows);print({k:v['mean_over_28_pairs'] for k,v in rows.items()},flush=True)
if __name__=='__main__':main()

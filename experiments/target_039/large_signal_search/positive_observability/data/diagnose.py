"""Quantify acquisition imbalance and distinguish logging predictors from future follow-up."""
import json
import sys
import numpy as np
from scipy.sparse import csr_matrix
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
from .stage import WORK,HERE,write,load_shard

POS_BINS=[1,3,10,30,100]
SIZE_BINS=[25,50,120,200]
GAP_BINS=[3601,86401,604801]


def encoded(columns):
    source=[np.unique(x,return_inverse=True)[1] for x in columns]
    offsets=np.r_[0,np.cumsum([r.max()+1 for r in source])]
    idx=np.stack([v+offsets[k] for k,v in enumerate(source)],axis=1)
    n,d=idx.shape
    return csr_matrix((np.ones(n*d),idx.ravel(),np.arange(0,(n+1)*d,d)),shape=(n,offsets[-1]))


def linear_predict(train,y,held):
    # Unit ridge on non-intercept coefficients; logaddexp avoids overflow.
    n=len(y)
    def loss(w):
        z=train@w[:-1]+w[-1];resid=expit(z)-y
        value=(np.logaddexp(0,z).sum()-np.dot(z,y)+.5*np.dot(w[:-1],w[:-1]))/n
        grad=np.r_[train.T@resid+w[:-1],resid.sum()]/n
        return value,grad
    out=minimize(loss,np.zeros(train.shape[1]+1),method='L-BFGS-B',jac=True,options={'maxiter':300,'ftol':1e-11})
    assert out.success or np.max(abs(out.jac))<2e-5,out.message
    return expit(held@out.x[:-1]+out.x[-1])


def log_loss(labels,p):
    return -np.where(labels,np.log(np.clip(p,1e-12,1)),np.log(np.clip(1-p,1e-12,1))).mean()


def roc_auc_score(labels,p):
    n=int(labels.sum());m=len(labels)-n
    return (rankdata(p)[labels].sum()-n*(n+1)/2)/(n*m)


def grouped(a,y,p):
    ix=np.argsort(a,kind='stable');groups=a[ix]
    st=np.r_[0,np.where(np.diff(groups))[0]+1];end=np.r_[st[1:],len(ix)]
    pair=[];n=0;wins=0.;ties=0
    for lo,hi in zip(st,end):
        use=ix[lo:hi];plus=p[use[y[use]]];minus=p[use[~y[use]]]
        if len(plus) and len(minus):
            delta=plus[:,None]-minus[None,:];v=(delta>0)+.5*(delta==0);n+=v.size
            wins+=v.sum();ties+=(delta==0).sum();pair.append(v.mean())
    return dict(mixed_menus=len(pair),pairs=n,mean_equal_menu=float(np.mean(pair)) if pair else None,
                overall=float(wins/n) if n else None,tied_pairs=int(ties))


def profile(values,y):
    return {str(int(k)):[int((values[y]==k).sum()),int((values[~y]==k).sum())] for k in np.unique(values)}


def main(soft=False):
    path=WORK/'anchor16' if soft else WORK
    rows=np.memmap(path/'diagnostic.bin',dtype='i4',mode='r').reshape(-1,14)
    uid,f,size,pos,cat,typ,src,vector,K,status,split,gap,added,slot=rows.T
    y=status==1
    # Raw logged positions need not be consecutive. Size here means number of listed candidates.
    pp=np.digitize(pos,POS_BINS);ss=np.digitize(size,SIZE_BINS)
    p_rel=np.digitize(pos/np.maximum(size,1),[.1,.25,.5,.75,.9,1.])
    lastfile=WORK/'logging-max-position.npz'
    if lastfile.exists():
        with np.load(lastfile) as z:allfeeds,maxpos=z['f'],z['pos']
    else:
        ff=[];vv=[]
        for n in range(512):
            fid,ofs,logged=load_shard(n,('feed','offset','pos'))
            ff.append(fid);vv.append(np.maximum.reduceat(logged,ofs[:-1]))
        keys=np.concatenate(ff);sort=np.argsort(keys);allfeeds=keys[sort];maxpos=np.concatenate(vv)[sort]
        # Strict and sensitivity may compute this harmless read cache concurrently.
        import os
        tmp=WORK/f'logging-max-position-{os.getpid()}.npz'
        np.savez(tmp,f=allfeeds,pos=maxpos);tmp.replace(lastfile)
    key=np.searchsorted(allfeeds,f);np.testing.assert_array_equal(allfeeds[key],f)
    last=maxpos[key];raw_edge=(pos==np.where(last>=30,last,last-2)).astype('i4')
    real_rel=np.digitize(pos/np.maximum(last,1),[.1,.25,.5,.75,.9,1.])
    geometry=[pp*5+ss,p_rel,real_rel,raw_edge,(last==pos).astype('i4'),np.digitize(K,[2,3,5,10])]
    frame=dict(logging=geometry,logging_candidate_category=geometry+[cat,vector],
               logging_only_previous_type_source=geometry+[typ,src],logging_and_previous_type_source=geometry+[cat,typ,src,vector],
               after_followup_geometry=geometry+[cat,typ,src,vector,np.digitize(gap,[3601,21601,86401,3*86400,7*86400]),np.digitize(added,[1,2,5,15,32,64,128])])
    assert not np.intersect1d(uid[split==1],uid[split==2]).size
    measures={}
    for name,features in frame.items():
        x=encoded(features)
        for horizon,limit in [('1h',3600),('24h',86400),('all',2**31-1)]:
            a=(split==1)&(gap<=limit);b=(split==2)&(gap<=limit)
            p=linear_predict(x[a],y[a],x[b]);prior=float(y[a].mean())
            measures[name+'_'+horizon]=dict(train_positive_observed=int(y[a].sum()),train_absent=int((~y[a]).sum()),
                held_positive_observed=int(y[b].sum()),held_absent=int((~y[b]).sum()),held_distinct_buyers=len(np.unique(uid[b])),
                auc=float(roc_auc_score(y[b],p)),nll=float(log_loss(y[b],p)),constant_train_nll=float(log_loss(y[b],np.full(len(p),prior))),
                conditional_pairs=grouped(f[b],y[b],p))
    distributions={k:profile(v,y) for k,v in [('logged_pos_bins',pp),('length_bins',ss),('gap_bins',np.digitize(gap,GAP_BINS)),('prior_event_type',typ),
             ('prior_event_source',src),('production_special_position',raw_edge),('added_bins',np.digitize(added,[1,2,5,15,32,64,128])),('vector_present',vector)]}
    count_r=np.zeros((6,32),'i8');missing=np.zeros(6,'i8');types=np.zeros(256,'i8');sources=np.zeros(256,'i8')
    previous=np.memmap('/tmp/avito-sequence-negatives/confirmed-menus.bin','i4',mode='r').reshape(-1,23)
    intersect=np.zeros(6,'i8');inc_gap=np.zeros((4,6),'i8')
    for n in range(512):
        folder=path/f'{n:03d}';st=np.load(folder/'status.npy',mmap_mode='r')
        rea=np.load(folder/'reason.npy',mmap_mode='r');typ_=np.load(folder/'type.npy',mmap_mode='r');src_=np.load(folder/'source.npy',mmap_mode='r')
        ix,off=load_shard(n,('idx','offset'));missing+=np.bincount(st[ix<0],minlength=6)
        for j in (1,2,3):
            for b in (1,2,4,8,16,32):count_r[j,int(np.log2(b))]+=np.sum((st==j)&((rea&b)>0))
        keep=st==1;types+=np.bincount(typ_[keep].astype('u1'),minlength=256);sources+=np.bincount(src_[keep].astype('u1'),minlength=256)
        old=previous[previous[:,3]==n];flags=st[off[old[:,4]]+old[:,11]]
        assert not (flags==0).any()
        intersect+=np.bincount(flags,minlength=6);gb=np.digitize(old[:,8]-old[:,7],GAP_BINS)
        for k in range(4):inc_gap[k]+=np.bincount(flags[gb==k],minlength=6)
    result=dict(rows=len(rows),position_bins=POS_BINS,size_bins=SIZE_BINS,gap_bins_seconds=GAP_BINS,
        profile_order=['observed','absent'],balance=distributions,logging_predictability=measures,
        missing_vector_by_status=missing.tolist(),reason_bits=['bad_id','duplicate_menu','old_event','repeated_new','category_changed','in_unmatched_new_tail'],
        reason_counts_by_status=count_r[:,:6].tolist(),observed_type_code={str(j):int(n) for j,n in enumerate(types) if n},
        observed_source_code={str(j):int(n) for j,n in enumerate(sources) if n},
        previous_617674_keys_status=intersect.tolist(),previous_keys_by_gap=inc_gap.tolist())
    write(HERE/('anchor16-diagnostics.json' if soft else 'strict-diagnostics.json'),result)
    print({k:(round(v['auc'],3),v['conditional_pairs']['mixed_menus'],round(v['conditional_pairs']['mean_equal_menu'],3)) for k,v in measures.items()},flush=True)
if __name__=='__main__':main('--anchor16' in sys.argv)

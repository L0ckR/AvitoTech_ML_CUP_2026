"""Fit only on early groups, calibrate a protected dose, evaluate true within-slate choices."""
import json
import numpy as np
from scipy.optimize import minimize

from ..sequential_transducer.context_readout.fit import make_baseline
from ..target_guided_updates.evaluate import assess, compare, official_scorer
from .stage import ARCHIVE, WORK, HERE, COMMON, CONDITIONAL, save

GRID=[0,1/32,1/16,1/8,1/4,1/2,1]


def center(x,offset):
    n=np.diff(offset)
    count=n[:,None] if x.ndim==2 else n
    return x-np.repeat(np.add.reduceat(x,offset[:-1],axis=0)/count,n,axis=0)


def fit(X,d):
    n=np.diff(d['off']);mask=np.repeat(d['fit'],n)
    off=np.r_[0,np.cumsum(n[d['fit']])];lens=np.diff(off)
    x=center(X[mask].astype('f8'),off)
    total=len(lens);y=d['y'][mask].astype('f8')
    b=d['b'][mask].astype('f8')
    y=y/np.repeat(np.add.reduceat(y,off[:-1]).clip(min=1),lens)
    assert abs(y.sum()-total)<1e-7
    scale=np.sqrt(np.mean(np.add.reduceat(x*x,off[:-1])/lens[:,None],axis=0)).clip(.003)
    x/=scale
    def loss(w):
        s=b+x@w
        sh=s-np.repeat(np.maximum.reduceat(s,off[:-1]),lens)
        exp=np.exp(sh);den=exp
        den=np.add.reduceat(den,off[:-1]);prob=exp/np.repeat(den,lens)
        val=(-y@sh+np.log(den).sum())/total+.02*(w@w)
        grad=x.T@(prob-y)/total+.04*w
        return float(val),grad
    opt=minimize(loss,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True,
                 options=dict(maxiter=240,gtol=5e-8,ftol=1e-12))
    assert opt.success, opt.message
    beta=opt.x/scale
    pred=np.zeros(len(X),'f8')
    for j in range(0,len(X),100000):pred[j:j+100000]=X[j:j+100000].astype('f8')@beta
    pred=center(pred,d['off'])
    return pred,{'coef':beta.tolist(),'iterations':int(opt.nit),'loss':float(opt.fun),
                 'gradient':float(np.max(abs(opt.jac)))}


def pair_stats(score,pair,d,feed_mask,ref):
    off=d['off'];f=d['f'];y=d['y'];a,b=pair.T
    use=feed_mask[np.searchsorted(off[1:],a,side='right')]
    a,b=a[use],b[use];out={'pairs':len(a),'discordant':int((y[a]!=y[b]).sum())}
    use=y[a]!=y[b];a,b=a[use],b[use]
    sign=(y[a].astype(float)-y[b])
    def correct(z):
        v=(z[a]-z[b])*sign
        return (v>0).astype(float)+.5*(v==0)
    q,old=correct(score),correct(ref)
    _,ix=np.unique(f[a],return_inverse=True)
    out.update(feeds=int(len(np.unique(ix))),accuracy=float(q.mean()),
               feed_accuracy=float((np.bincount(ix,weights=q)/np.bincount(ix)).mean()),
               correct=int((q==1).sum()),ties=int((q==.5).sum()),
               fixed=int(((old==0)&(q==1)).sum()),spoiled=int(((old==1)&(q==0)).sum()))
    return out


def main():
    with np.load(ARCHIVE) as z:d={k:z[k] for k in ('f','i','y','b','off','fit','cal','early','late')}
    master,b,fitmask,_=make_baseline()
    n=np.diff(d['off'])
    np.testing.assert_array_equal(fitmask,np.repeat(d['fit'],n))
    np.testing.assert_array_equal(b,d['b'])
    for k in 'fiy':np.testing.assert_array_equal(d[k],master[k])
    pair=np.load(WORK/'pairs.npy');a,q=pair.T
    order=np.lexsort((d['i'],-b,d['f']))
    rank=np.empty(len(b),'i4');rank[order]=np.arange(len(b))-np.repeat(d['off'][:-1],n)
    assert np.max(abs(rank[a]-rank[q]))<=10
    x=np.load(WORK/'val.npy',mmap_mode='r')
    D=len(COMMON);width=len(CONDITIONAL)
    s={};weights={}
    s['common'],weights['common']=fit(x[:,:D],d)
    s['full'],weights['full']=fit(x[:,:D+width],d)
    sh=np.column_stack([x[:,:D],x[:,D+width:]])
    s['full_sham'],weights['full_sham']=fit(sh,d);del sh
    s['conditional']=s['full']-s['common'];s['conditional_sham']=s['full_sham']-s['common']
    s['coefficient']=x[:,D+CONDITIONAL.index('coef_half32')].astype('f8')
    s['coefficient_sham']=x[:,D+width+CONDITIONAL.index('coef_half32')].astype('f8')
    s['plain_kernel']=x[:,COMMON.index('mean_half32')].astype('f8')
    s['plain_cosine']=x[:,COMMON.index('cos_half32')].astype('f8')
    gate=d['fit']
    def rms(z):
        cz=center(z.astype('f8'),d['off'])
        return float(np.sqrt(np.mean((np.add.reduceat(cz*cz,d['off'][:-1])/n)[gate])))
    ref_rms=rms(b)
    scale={k:ref_rms/rms(v) for k,v in s.items()}
    scale.update(conditional_sham=scale['conditional'],full_sham=scale['full'],coefficient_sham=scale['coefficient'])
    save('fit',{'arms':weights,'base_rms':ref_rms,'scales':scale})
    scopes={k:np.repeat(d[k],n) for k in ['cal','early','late']}
    def judge(z,tag,verify=False):
        m=scopes[tag]
        return assess(z[m],d['f'][m],d['i'][m],d['y'][m],official_scorer() if verify else None)
    def score(key,a):
        return b if not a else (b.astype('f8')+a*scale[key]*s[key]).astype('f4')
    ref={k:judge(b,k,True) for k in scopes}
    curve={k:[float((judge(score(k,a),'cal')['ndcg']-ref['cal']['ndcg']).mean()) for a in GRID] for k in s}
    alpha={k:GRID[int(np.argmax(v))] for k,v in curve.items()}
    out={'grid':GRID,'curves':curve,'selected':alpha,'waves':{}}
    for tag in ['early','late']:
        base=ref[tag];y=d['y'][scopes[tag]]
        row={'base':float(base['ndcg'].mean()),'feeds':len(base['ndcg']),
             'base_hard':pair_stats(b,pair,d,d[tag],b),'arms':{}}
        for key,z in s.items():
            partner=key.replace('_sham','')
            m={}
            for ab,w in [('selected',alpha[key]),('matched_dose',alpha[partner]),('fixed_eighth',.125)]:
                new=score(key,w);j=judge(new,tag,key=='conditional' and ab=='selected')
                m[ab]={'weight':w,'full':compare(j,base,y),'hard':pair_stats(new,pair,d,d[tag],b)}
            m['standalone_hard']=pair_stats(z,pair,d,d[tag],b)
            row['arms'][key]=m
        out['waves'][tag]=row
    passed=all(r['arms']['conditional']['selected']['full']['delta']>max(0,r['arms']['conditional_sham']['selected']['full']['delta'],r['arms']['conditional_sham']['matched_dose']['full']['delta']) for r in out['waves'].values())
    out['test_qualified']=passed
    save('official',out)
    for tag,row in out['waves'].items():
        print(tag,{k:(alpha[k],round(v['selected']['full']['delta'],7),round(v['fixed_eighth']['full']['delta'],7)) for k,v in row['arms'].items()},flush=True)


if __name__=='__main__':main()

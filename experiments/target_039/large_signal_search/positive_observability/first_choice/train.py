"""Jointly optimize six separate full-menu categorical likelihoods, sharing only the feature matrix."""
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from .features import NC
from .roster import WORK,write
from ..browsing_passes.next_choice.fit import measures
from ...input_information.sequence_negatives.assess import hash64


ARMS=('first','top','ordinary','matched','matched_strict','shuffled')
RIDGE=.025


def target_moment(x,r,fit,ptr):
    mean=[];pstar=r['first'][fit]
    for k in ARMS:
        if k=='ordinary':
            p0=r['positive_offset'];all_rows=np.repeat(fit,np.diff(p0))
            local=r['positive_slots'][all_rows];count=r['count'][fit];gr=np.repeat(np.arange(len(count)),count)
            a=ptr[gr]+local
            mean.append(np.sum(x[a].astype('f8')/count[gr,None],axis=0)/len(count))
        else:
            loc=(np.where((r['match_code']!=0)&(r['match_cat']!=0)&(r['match_pos_gap']<=10),r['matched'],r['first']) if k=='matched_strict' else r[k])
            mean.append(x[ptr[:-1]+loc[fit]].mean(axis=0,dtype='f8'))
    return np.column_stack(mean)


def main():
    r=dict(np.load(WORK/'roster.npz'));raw=np.load(WORK/'train-features.npy',mmap_mode='r')
    train=r['split']==1;sizes=r['size'];orig=np.r_[0,sizes.cumsum()];sz=sizes[train]
    fitrows=np.repeat(train,sizes);ptr=np.r_[0,sz.cumsum()];nf=len(sz);p=raw.shape[1];h=len(ARMS)
    rng=np.random.default_rng(955037);sample=np.sort(rng.choice(np.flatnonzero(train),4096,replace=False));s=sizes[sample]
    g=np.repeat(np.arange(len(s)),s);off=np.r_[0,s.cumsum()]
    idx=orig[sample[g]]+np.arange(s.sum())-off[g]
    xx=raw[idx].astype('f8');ww=1/(len(s)*s[g]);center=ww@xx;scale=np.sqrt(ww@((xx-center)**2)).clip(.04,None)
    xt=np.clip((xx-center)/scale,-6,6);xm=np.add.reduceat(xt,off[:-1],axis=0)/s[:,None]
    xt-=xm[g];curvature=xt.T@(xt*ww[:,None])+RIDGE*np.eye(p)
    inv=solve_triangular(np.linalg.cholesky(curvature).T,np.eye(p),lower=False)
    x=raw[fitrows]
    np.subtract(x,center.astype('f4'),out=x);np.divide(x,scale.astype('f4'),out=x);np.clip(x,-6,6,out=x)
    mu=target_moment(x,r,train,ptr)
    group=np.repeat(np.arange(nf,dtype='i4'),sz);calls=0
    def fn(theta):
        nonlocal calls
        beta=inv@theta.reshape(p,h)
        loss=np.zeros(h,'f8');grad=np.zeros((p,h),'f8')
        for lo in range(0,nf,7000):
            hi=min(lo+7000,nf); sl=slice(ptr[lo],ptr[hi]);starts=ptr[lo:hi]-ptr[lo];groups=group[sl]-lo
            x0=x[sl];sc=x0@np.ascontiguousarray(beta,dtype='f4')
            top=np.maximum.reduceat(sc,starts,axis=0);sc-=top[groups];np.exp(sc,out=sc)
            den=np.add.reduceat(sc,starts,axis=0)
            loss+=np.sum(top+np.log(den),axis=0,dtype='f8')
            sc/=den[groups];grad+=x0.T@sc
        loss=loss/nf-np.sum(beta*mu,axis=0)+.5*RIDGE*(beta*beta).sum(axis=0)
        grad=inv.T@(grad/nf-mu+RIDGE*beta)
        calls+=1
        if calls%5==0:print('objective',calls,loss.mean(),np.max(abs(grad)),flush=True)
        return loss.sum(),grad.ravel()
    sol=minimize(fn,np.zeros(p*h),jac=True,method='L-BFGS-B',options={'ftol':2e-9,'gtol':4e-5,'maxiter':40,'maxls':15})
    coef=inv@sol.x.reshape(p,h)
    np.savez(WORK/'model.npz',coef=coef.astype('f4'),center=center.astype('f4'),scale=scale.astype('f4'),names=ARMS)
    write('optimization',dict(menus=nf,candidates=int(ptr[-1]),iterations=sol.nit,calls=calls,maximum_gradient=float(np.abs(sol.jac).max()),
                              message=sol.message,converged=bool(sol.success),ridge=RIDGE,arms=ARMS,content_width=NC))
    print('optimization done',sol.message,flush=True)
    del x
    hold=~train;sr=sizes[hold];ph=np.r_[0,sr.cumsum()];gr=np.repeat(np.arange(len(sr),dtype='i4'),sr)
    xh=np.clip((raw[np.repeat(hold,sizes)]-center.astype('f4'))/scale.astype('f4'),-6,6)
    blind=xh[:,:NC]@coef[:NC].astype('f4');logged=blind+xh[:,NC:]@coef[NC:].astype('f4')
    first=r['first'][hold];top=r['top'][hold];ordinary=r['ordinary'][hold];other=r['matched'][hold]
    out={}
    for a,k in enumerate(ARMS):
        vals={}
        for mode,pred in [('blind',blind[:,a]),('with_position',logged[:,a])]:
            for lab,slots in [('first',first),('top',top),('ordinary_one',ordinary)]:
                yy=np.zeros(len(pred),'i1');yy[ph[:-1]+slots]=1
                vals[mode+'_'+lab]=measures(pred,ph,gr,yy)
            for lab,mask,rival in [('different_from_top',first!=top,top),('observed_alternative',(first!=other)&
                (r['match_code'][hold]!=0)&(r['match_cat'][hold]!=0)&(r['match_pos_gap'][hold]<=10),other)]:
                delta=pred[ph[:-1][mask]+first[mask]]-pred[ph[:-1][mask]+rival[mask]]
                vals[mode+'_'+lab]=dict(pairs=len(delta),correct=int((delta>0).sum()),tied=int((delta==0).sum()))
        out[k]=vals
    write('source-held',out)
if __name__=='__main__':main()

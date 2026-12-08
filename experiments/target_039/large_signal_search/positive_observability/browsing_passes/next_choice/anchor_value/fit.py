"""Forecast conditional inverse ideal DCG and compare a separate listwise source objective."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from ..data import ARCHIVE
from .stage import WORK,ARMS,write


REGULARIZATION=.02


def risk(x,wt,y):
    def objective(theta):
        v=x@theta[:-1]+theta[-1];p=expit(v)
        error=wt*(p-y)
        loss=wt@(np.logaddexp(0,v)-y*v)
        return loss+.5*REGULARIZATION*(theta[:-1]@theta[:-1]),np.r_[x.T@error+REGULARIZATION*theta[:-1],error.sum()]
    init=np.zeros(1+x.shape[1]);mu=wt@y;init[-1]=np.log(mu/(1-mu))
    return minimize(objective,init,jac=True,method='L-BFGS-B',options={'ftol':1e-12,'gtol':1e-8,'maxiter':160})


def rank(x,b,y,ptr,goal):
    sizes=np.diff(ptr);group=np.repeat(np.arange(len(sizes)),sizes); mass=np.add.reduceat(goal,ptr[:-1]); nf=len(sizes)
    def objective(theta):
        z=b+x@theta
        top=np.maximum.reduceat(z,ptr[:-1]);e=np.exp(z-top[group]);den=np.add.reduceat(e,ptr[:-1])
        p=e/den[group]; val=((top+np.log(den))@mass-z@goal)/nf
        return val+.5*REGULARIZATION*(theta@theta),x.T@(p*mass[group]-goal)/nf+REGULARIZATION*theta
    return minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'ftol':1e-12,'gtol':1e-7,'maxiter':160})


def main(candidate_measure=False):
    d=np.load(ARCHIVE);off=d['off'];length=np.diff(off);groups=np.repeat(np.arange(len(length)),length)
    y=d['y'].astype(bool);counts=np.add.reduceat(y.astype('i4'),off[:-1]);assert counts.min()>=1
    idc=np.r_[0,np.cumsum(1/np.log2(np.arange(1,int(counts.max())+1)+1))]
    target=1/idc[counts];b=d['b'].astype('f8')
    training=d['fit'][groups];pos=training&y;nf=d['fit'].sum()
    denominator=length if candidate_measure else counts
    wp=1/denominator[groups[pos]];wp=wp/wp.sum()
    np.testing.assert_allclose(wp.sum(),1.)
    suffix='-uniform-candidate' if candidate_measure else ''
    ptr=np.r_[0,length[d['fit']].cumsum()]
    raw=np.load(WORK/'static.npy',mmap_mode='r');goals=y[training]*target[groups[training]]
    report={}; preds={}
    for arm in ('static',*ARMS):
        design=raw if arm=='static' else np.column_stack((raw,np.load(WORK/(arm+'.npy'),mmap_mode='r')))
        df=design[pos].astype('f8');avg=wp@df;sd=np.sqrt(wp@((df-avg)**2)).clip(.015,None)
        df=np.clip((df-avg)/sd,-6,6);fit=risk(df,wp,target[groups[pos]])
        cp=fit.x
        sig=np.zeros(len(groups),'f8')
        for start in range(0,len(groups),100000):
            sl=slice(start,start+100000);mat=np.clip((design[sl]-avg)/sd,-6,6)
            sig[sl]=expit(mat@cp[:-1]+cp[-1])
        preds['value_'+arm]=sig.astype('f4')
        stats={}
        for period in ('fit','cal','early','late'):
            q=d[period][groups]&y;goal=target[groups[q]];beta=1/denominator[groups[q]];beta=beta/beta.sum()
            p=sig[q];err=p-goal
            stats[period]=dict(menus=int(d[period].sum()),positives=int(q.sum()),true_mean=float(beta@goal),predicted_mean=float(beta@p),
                mse=float(beta@(err**2)),mae=float(beta@abs(err)),quasi_logloss=float(-beta@(goal*np.log(p)+(1-goal)*np.log1p(-p))),
                singleton_fraction=float(np.mean(counts[d[period]]==1)))
        if candidate_measure:
            assert fit.success
            report[arm]=dict(positive_model=stats,conditional_fit=dict(converged=bool(fit.success),iterations=fit.nit,objective=fit.fun))
            np.savez(WORK/('model-'+arm+suffix+'.npz'),conditional_center=avg,conditional_scale=sd,conditional_coef=cp)
            continue
        # Equal feed weights for the second loss; each positive's target mass is y/IDCG.
        dt=design[training].astype('f8');wr=np.repeat(1/(nf*length[d['fit']]),length[d['fit']])
        mu=wr@dt;scale=np.sqrt(wr@((dt-mu)**2)).clip(.015,None)
        xx=np.clip((dt-mu)/scale,-6,6);res=rank(xx,b[training],y[training],ptr,goals)
        corr=np.zeros(len(groups),'f4')
        for start in range(0,len(groups),100000):
            sl=slice(start,start+100000);corr[sl]=np.clip((design[sl]-mu)/scale,-6,6)@res.x
        preds['direct_'+arm]=corr
        report[arm]=dict(positive_model=stats,
                conditional_fit=dict(converged=bool(fit.success),iterations=fit.nit,objective=fit.fun,grad_max_abs=np.abs(fit.jac).max()),
                listwise_fit=dict(converged=bool(res.success),iterations=res.nit,objective=res.fun,grad_max_abs=np.abs(res.jac).max()))
        assert fit.success and res.success
        np.savez(WORK/('model-'+arm+'.npz'),conditional_center=avg,conditional_scale=sd,conditional_coef=cp,
                 listwise_center=mu,listwise_scale=scale,listwise_coef=res.x)
        print(arm,stats['cal']['mse'],flush=True)
    write('prediction'+suffix,report);np.savez(WORK/('predictions'+suffix+'.npz'),**preds)
if __name__=='__main__':
    import sys
    main('--uniform-candidate' in sys.argv)

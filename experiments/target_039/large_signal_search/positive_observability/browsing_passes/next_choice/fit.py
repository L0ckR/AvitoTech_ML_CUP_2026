"""Complete risk-set conditional logistic training and independent held-slate monitoring."""
import numpy as np
from scipy.optimize import minimize
from .data import NA,WORK, save

ARMS=('plain','real','sham')


def distribution(z,off,groups):
    top=np.maximum.reduceat(z,off[:-1])
    ex=np.exp(z-top[groups])
    sums=np.add.reduceat(ex,off[:-1])
    return ex/sums[groups], top+np.log(sums)


def measures(z,off,groups,y):
    prob,lse=distribution(z,off,groups)
    gold=np.flatnonzero(y)
    rank=1+np.add.reduceat((z>z[gold][groups]).astype('i4'),off[:-1])
    ties=np.add.reduceat((z==z[gold][groups]).astype('i4'),off[:-1])-1
    rank+=ties  # pessimistic stable competition tie policy
    return dict(menus=len(gold),nll=float((lse-z[gold]).mean()),mrr=float((1/rank).mean()),
                top1_correct=int(np.sum(rank==1)),ndcg_next=float((1/np.log2(rank+1)).mean()),mean_rank=float(rank.mean()))


def main():
    raw={k:np.load(WORK/(k+'.npy'),mmap_mode='r') for k in ('common','real','sham')}
    off=np.load(WORK/'offset.npy');menu=np.load(WORK/'roster.npy')
    yy=np.load(WORK/'label.npy')
    sizes=np.diff(off)
    idx={name:np.flatnonzero(np.repeat(menu[:,7]==s,sizes)) for name,s in [('fit',1),('held',2)]}
    stats={};params={}
    for arm in ARMS:
        def matrix(ix):
            main=raw['common'][ix]
            return main if arm=='plain' else np.column_stack((main,raw[arm][ix]))
        x=matrix(idx['fit'])
        # Scale from a fixed row grid of training features; preserving offsets cancels in the softmax.
        pilot=x[::17];scale=np.maximum(pilot.std(axis=0,dtype='f8'),.035).astype('f4')
        center=pilot.mean(axis=0,dtype='f8').astype('f4')
        np.subtract(x,center,out=x);np.divide(x,scale,out=x);np.clip(x,-6,6,out=x)
        sz=sizes[menu[:,7]==1];ptr=np.r_[0,sz.cumsum()];groups=np.repeat(np.arange(len(sz),dtype='i4'),sz)
        y=yy[idx['fit']];gold=np.flatnonzero(y)
        assert np.array_equal(np.add.reduceat(y,ptr[:-1]),np.ones(len(sz)))
        # Equal weight per menu. Ridge is imposed on standardized coefficients.
        penalty=.018
        def obj(w):
            z=x@w.astype('f4');p,lse=distribution(z,ptr,groups)
            loss=(lse-z[gold]).mean(dtype='f8')
            p[gold]-=1
            deriv=(x.T@p).astype('f8')/len(sz)
            return loss+.5*penalty*(w@w),deriv+penalty*w
        sol=minimize(obj,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',
                     options={'ftol':3e-8,'gtol':1.5e-5,'maxiter':65})
        w=sol.x.astype('f4')
        params.update({arm+'_coef':w,arm+'_scale':scale,arm+'_center':center})
        stats[arm]=dict(iterations=int(sol.nit),converged=bool(sol.success),message=sol.message,
                        train_loss=float(sol.fun),gradient_inf=float(np.max(abs(sol.jac))),held={})
        del x
        sz=sizes[menu[:,7]==2];ptr=np.r_[0,sz.cumsum()];groups=np.repeat(np.arange(len(sz),dtype='i4'),sz)
        ix=idx['held'];y=yy[ix];common=raw['common'][ix];nc=common.shape[1]
        common=np.clip((common-center[:nc])/scale[:nc],-6,6)
        zs=common[:,:NA]@w[:NA];zp=common[:,NA:]@w[NA:nc]
        for test in (['plain'] if arm=='plain' else ['real','sham']):
            zr=0. if test=='plain' else np.clip((raw[test][ix]-center[nc:])/scale[nc:],-6,6)@w[nc:]
            for name,z in [('with_logging_position',zs+zp+zr),('no_position',zs+zr)]:
                stats[arm]['held'][test+'_'+name]=measures(z,ptr,groups,y)
        print(arm,sol.nit,sol.message,stats[arm]['held'],flush=True)
    np.savez(WORK/'model.npz',**params)
    save('training',stats)

if __name__=='__main__':main()

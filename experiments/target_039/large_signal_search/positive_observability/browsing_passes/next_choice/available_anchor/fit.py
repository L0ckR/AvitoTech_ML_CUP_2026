"""Repeat the observed next-choice risk set with relations evaluable on a published history item."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from ..data import WORK as SOURCE, NA, NO
from ..fit import distribution,measures


HERE=Path(__file__).resolve().parent
WORK=SOURCE/'available-anchor'
NC=NA+NO
NR=10


def write(name, data):
    (HERE/(name+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False,default=lambda v:v.item())+'\n')


def main():
    WORK.mkdir(exist_ok=True)
    common=np.load(SOURCE/'common.npy',mmap_mode='r')
    relation={k:np.load(SOURCE/(k+'.npy'),mmap_mode='r') for k in ('real','sham')}
    sizes=np.diff(np.load(SOURCE/'offset.npy'));grp=np.load(SOURCE/'roster.npy')[:,7]
    labels=np.load(SOURCE/'label.npy');params={};reports={}
    for arm in ('plain','real','sham'):
        m=grp==1;idx=np.flatnonzero(np.repeat(m,sizes));y=labels[idx];gold=np.flatnonzero(y)
        z=common[idx] if arm=='plain' else np.column_stack((common[idx],relation[arm][idx,:NR]))
        sz=sizes[m];offs=np.r_[0,sz.cumsum()];groups=np.repeat(np.arange(len(sz),dtype='i4'),sz)
        assert (np.add.reduceat(y,offs[:-1])==1).all()
        ctr=z[::17].mean(axis=0,dtype='f8').astype('f4'); sc=np.maximum(z[::17].std(axis=0,dtype='f8'),.035).astype('f4')
        np.subtract(z,ctr,out=z);np.divide(z,sc,out=z);np.clip(z,-6,6,out=z)
        def loss(w):
            pred=z@w.astype('f4');p,lse=distribution(pred,offs,groups)
            value=(lse-pred[gold]).mean(dtype='f8');p[gold]-=1
            deriv=(z.T@p).astype('f8')/len(offs[:-1])
            return value+.009*(w@w),deriv+.018*w
        res=minimize(loss,np.zeros(z.shape[1]),jac=True,method='L-BFGS-B',options={'ftol':3e-8,'gtol':1.5e-5,'maxiter':65})
        coef=res.x.astype('f4');params.update({arm+'_coef':coef,arm+'_center':ctr,arm+'_scale':sc});del z
        assert np.isfinite(coef).all()
        m=grp==2;ii=np.flatnonzero(np.repeat(m,sizes));y=labels[ii];sz=sizes[m]
        ptr=np.r_[0,sz.cumsum()];groups=np.repeat(np.arange(len(sz),dtype='i4'),sz)
        cc=np.clip((common[ii]-ctr[:NC])/sc[:NC],-6,6)
        held={};static=cc[:,:NA]@coef[:NA];position=cc[:,NA:]@coef[NA:NC]
        for test in (('plain',) if arm=='plain' else ('real','sham')):
            delta=0 if test=='plain' else np.clip((relation[test][ii,:NR]-ctr[NC:])/sc[NC:],-6,6)@coef[NC:]
            for setting,v in [('blind',static+delta),('with_logged_position',static+delta+position)]:
                held[test+'_'+setting]=measures(v,ptr,groups,y)
        reports[arm]=dict(held=held,converged=bool(res.success),message=res.message,iterations=res.nit)
        print(arm,held,flush=True)
    np.savez(WORK/'model.npz',**params);write('training',reports)
if __name__=='__main__':main()

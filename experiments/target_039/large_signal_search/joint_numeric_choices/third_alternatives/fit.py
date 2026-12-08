"""Conditional choice at fixed two IDs with nuisance-adjusted third-menu surfaces."""
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from .data import HERE,WORK,TRAJ,TAGS,BANK_END,ar


def phi(x,r,c):
    x=x.reshape(-1,5);r=r.reshape(-1,5);c=c.ravel()
    cross=np.column_stack([x[:,i]*x[:,j] for i in range(5) for j in range(i)])
    assert np.all((c>=0)&(c<64))
    return np.column_stack([x,x*x,cross,r,r*r,np.eye(64,dtype='f4')[c]]).astype('f4')


def load(name):
    root=TRAJ/name
    z=np.load(WORK/(name+'.npz'))
    ps=ar(root,'pos').astype('f4')
    n=ar(root,'size').astype('f4')
    cos=ar(root,'user_cos').astype('f4').ravel()
    own=phi(ar(root,'x'),ar(root,'rank'),ar(root,'cat'))
    nuisance=np.column_stack([cos,cos*cos,np.log1p(ps),ps/n,(ps/n)**2,np.log1p(np.maximum(n-ps,0)),
        ps[:,None]<=np.array([2,5,10,20,40,80,160]),(ps/n)[:,None]<=np.array([.05,.1,.25,.5,.75,.9])]).astype('f4')
    return dict(own=own, nuisance=nuisance, real=z['real'].reshape(len(ps),-1),sham=z['sham'].reshape(len(ps),-1),
                time=np.repeat(z['time'],2))


def diff(rows):
    a=rows.reshape(-1,2,2,rows.shape[-1])
    return (a[:,:,0]-a[:,:,1]).sum(1)


def erg(w,v):
    return np.einsum('n,nj->j',w,v,optimize=True)


def conditional(rows,w,fixed,penalty):
    x=diff(rows).astype('f8')
    wrow=np.repeat(w,4)/4
    mean=erg(wrow,rows)
    var=erg(wrow,(rows-mean)**2)
    scale=np.maximum(np.sqrt(np.maximum(var,0)),np.sqrt(erg(w,x*x)))
    active=((np.abs(x)>1e-6).sum(0)>=100)&(scale>1e-6)
    design=x[:,active]/scale[active]
    def objective(theta):
        score=fixed+design@theta
        return w@np.logaddexp(0,-score)+penalty*.5*(theta@theta), -(w*expit(-score))@design+penalty*theta
    opt=minimize(objective,np.zeros(active.sum()),jac=True,method='L-BFGS-B',
                 options=dict(maxiter=500,gtol=1e-9,ftol=1e-12))
    assert opt.success,opt.message
    result=np.zeros(len(scale))
    result[active]=opt.x/scale[active]
    return result


def accuracy(values):
    return float(((values>0)+.5*(values==0)).mean())


def projection(own,h,w):
    m=erg(w,own);s=np.sqrt(erg(w,(own-m)**2)).clip(min=.025)
    z=(own-m)/s
    hm=erg(w,h)
    coef=np.linalg.solve(z.T@(z*w[:,None])+.01*np.eye(z.shape[1]),z.T@((h-hm)*w[:,None]))
    slope=coef/s[:,None];bias=hm-m@slope
    return slope,bias


def train():
    tables=[];counts=[]
    for tag in TAGS[:2]:
        z=load(tag);keep=np.min(z['time'].reshape(-1,4),axis=1)>=BANK_END
        counts.append(int(keep.sum()))
        tables.append({k:x[np.repeat(keep,4)] for k,x in z.items() if k!='time'})
    d={k:np.concatenate([q[k] for q in tables]) for k in tables[0]}
    w=np.concatenate([np.full(n,.5/n,'f8') for n in counts])
    wr=np.repeat(w/4,4)
    baseline=np.column_stack([d['own'],d['nuisance']])
    base=conditional(baseline,w,0.,.005)
    fixed=diff(baseline)@base
    params={'baseline':base}
    for key in ['real','sham']:
        slope,bias=projection(d['own'],d[key],wr)
        residual=d[key]-(d['own']@slope+bias)
        theta=conditional(residual,w,fixed,.05)
        params[key+'_head']=theta;params[key+'_projected']=slope@theta;params[key+'_bias']=bias@theta
    np.savez(WORK/'parameters.npz',**params)
    return counts,params


def source(counts,p):
    fit_users=[]
    for tag in TAGS[:2]:
        times=np.load(WORK/(tag+'.npz'))['time'].reshape(-1,2)
        fit_users.append(np.unique(ar(TRAJ/tag,'roster')[times.min(1)>=BANK_END,4:6]))
    held_users=np.unique(np.concatenate([ar(TRAJ/tag,'roster')[:,4:6].ravel() for tag in TAGS[2:]]))
    assert not np.intersect1d(np.union1d(*fit_users),held_users).size
    out=dict(fit_assignments=dict(zip(TAGS[:2],counts)),
             fit_strata_shared_buyers=len(np.intersect1d(*fit_users)),
             fit_buyers_seen_in_late_source=0,sets={})
    for tag in TAGS:
        d=load(tag)
        if tag.startswith('early'):
            keep=np.min(d['time'].reshape(-1,4),axis=1)>=BANK_END
            d={k:x[np.repeat(keep,4)] for k,x in d.items()}
        native=(np.column_stack([d['own'],d['nuisance']])@p['baseline']).reshape(-1,2,2)
        values={'baseline':native}
        for k,arm in [('real','real'),('sham','sham'),('real_on_sham','real')]:
            data='sham' if k=='real_on_sham' else k
            r=(d[data]@p[arm+'_head']-d['own']@p[arm+'_projected']-p[arm+'_bias']).reshape(-1,2,2)
            values[k]=native+r
        scores={}
        for k,z in values.items():
            each=z[:,:,0]-z[:,:,1];margin=each.sum(1)
            unchanged=(native[:,:,0]-native[:,:,1]).sum(1)
            scores[k]=dict(accuracy=accuracy(margin),per_display_accuracy=accuracy(each),logloss=float(np.logaddexp(0,-margin).mean()),
                           fixes=int(((unchanged<0)&(margin>0)).sum()),harms=int(((unchanged>0)&(margin<0)).sum()))
        out['sets'][tag]=dict(assignments=len(native),scores=scores)
    (HERE/'source.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    source(*train())

"""Conditional positive-vs-positive choice; timestamps/positions in training offset only."""
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from .data import WORK,write
from ...input_information.sequence_negatives.choice_pilot.data import WORK as VWORK,NSTATIC,NF
from ...input_information.sequence_negatives.choice_pilot.train import Model,predict,nuisance,screen_features
from ...input_information.sequence_negatives.assess import hash64

SEED=31017
ARMS=('real','sham','item')
RIDGE=.025


def fake_winners(d):
    p=d['positions'];order=np.lexsort((d['items'],p),axis=1)
    win=(order==0).argmax(axis=1)
    seconds=d['new_t']-d['old_t']
    mix=np.c_[np.digitize(d['size'],[25,60,120]),np.digitize(abs(p[:,0]-p[:,1]),[2,5,10,30]),
              np.digitize(p.mean(1),[5,20,60]),np.digitize(seconds,[3600,86400,3*86400]),d['category'][:,0]==d['category'][:,1]]
    strata=np.unique(mix,axis=0,return_inverse=True)[1];ctrl=win.copy()
    rng=np.random.default_rng(SEED+1)
    for h in np.unique(strata):
        idx=rng.permutation(np.flatnonzero(strata==h));ctrl[idx]=np.roll(win[idx],1)
    assert np.array_equal(np.bincount(win,minlength=2),np.bincount(ctrl,minlength=2))
    return order[np.arange(len(win)),ctrl],int((np.bincount(strata)==1).sum())


def extra(d):
    base=screen_features(d)
    h=(np.log1p((d['new_t']-d['old_t'])/3600)/3).clip(0,3)
    return np.dstack([base,base*h[:,None,None]])


def measure(scores,d):
    z=scores[:,0]-scores[:,1];seconds=d['new_t']-d['old_t'];diff=d['positions'][:,0]-d['positions'][:,1]
    same=d['category'][:,0]==d['category'][:,1]
    scopes={'all':np.ones(len(z),bool),'same_category':same,'different_category':~same,
            'near10':abs(diff)<=10,'same_near10':same&(abs(diff)<=10),
            'gap24h':seconds<=86400,'gap1h':seconds<=3600,'visible_higher':diff<0,'visible_lower':diff>0}
    out={}
    for name,m in scopes.items():
        if not m.any():out[name]={'pairs':0};continue
        delta=z[m].astype('f8');acc=(delta>0)+.5*(delta==0)
        out[name]={'pairs':len(delta),'pair_accuracy':float(acc.mean()),'log_loss':float(np.logaddexp(0.,-delta).mean()),
                   'mean_margin':float(delta.mean()),'ties':int((delta==0).sum())}
    return out


def linear_features(x,c,mean,sd,item):
    vals=np.clip((x-mean)/sd,-6,6).astype('f4')
    if item:vals[...,NSTATIC:]=0
    return np.concatenate([vals,np.eye(128,dtype='f4')[c]],axis=-1)


def fit_linear(fit,arm,y,screen,mean,sd):
    x=linear_features(fit['X'],fit['category'],mean,sd,arm=='item')
    direction=1-2*y
    diff=(x[:,0]-x[:,1])*direction[:,None]
    nuisance_offset=(screen[:,0]-screen[:,1])*direction
    def fun(w):
        margin=diff@w+nuisance_offset
        return np.logaddexp(0.,-margin).mean()+.5*RIDGE*w@w,-(diff.T@expit(-margin))/len(y)+RIDGE*w
    opt=minimize(fun,np.zeros(diff.shape[1]),jac=True,method='L-BFGS-B')
    assert opt.success
    return opt.x


def train_model(d,arm,y,screen,mean,sd):
    torch.manual_seed(SEED);rng=np.random.default_rng(SEED+2)
    perm=np.argsort(rng.random(d['positions'].shape),axis=1)
    x=np.clip((d['X']-mean)/sd,-6,6)
    if arm=='item':x[...,NSTATIC:]=0
    xt=torch.from_numpy(np.take_along_axis(x,perm[:,:,None],axis=1))
    ct=torch.from_numpy(np.take_along_axis(d['category'],perm,axis=1).astype('i8'))
    label=torch.from_numpy((perm==y[:,None]).argmax(axis=1));off=torch.from_numpy(np.take_along_axis(screen,perm,axis=1).astype('f4'))
    model=Model();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    losses=[]
    for epoch in range(6):
        indices=rng.permutation(len(y));cum=0.
        for start in range(0,len(indices),256):
            k=indices[start:start+256];opt.zero_grad(set_to_none=True)
            loss=torch.nn.functional.cross_entropy(model(xt[k],ct[k])+off[k],label[k])
            loss.backward();opt.step();cum+=float(loss.detach())*len(k)
        losses.append(cum/len(y))
    return model.eval(),losses


def main(work=WORK,writer=write):
    torch.set_num_threads(3);torch.set_num_interop_threads(1)
    a=dict(np.load(work/'fit.npz'));b=dict(np.load(work/'hold.npz'))
    x=a['X'];mean=x.mean((0,1),dtype='f8').astype('f4');sd=np.maximum(x.std((0,1),dtype='f8'),.025).astype('f4')
    sham,n_single=fake_winners(a);f=extra(a)
    vx=np.load(VWORK/'val-X.npy',mmap_mode='r');vc=np.load(VWORK/'val-cat.npy')
    info={'train_buyers':len(x),'hold_buyers':len(b['uid']),'sham_agrees':float(np.mean(sham==0)),
          'sham_singleton_strata':n_single,'model':'MLP' if len(x)>=3000 else 'ridge logistic','arms':{}}
    hold={}
    for arm in ARMS:
        y=sham if arm=='sham' else np.zeros(len(x),'i4')
        nw=nuisance(f,y);screen=f@nw
        if len(x)>=3000:
            model,loss=train_model(a,arm,y,screen,mean,sd)
            pred=predict(model,b['X'],b['category'],arm=='item',mean,sd)
            val=predict(model,vx,vc,arm=='item',mean,sd)
            torch.save({'state':model.state_dict(),'mean':mean.tolist(),'sd':sd.tolist()},work/f'{arm}.pt')
        else:
            w=fit_linear(a,arm,y,screen,mean,sd);loss=[]
            pred=linear_features(b['X'],b['category'],mean,sd,arm=='item')@w
            val=np.concatenate([linear_features(vx[k:k+8192],vc[k:k+8192],mean,sd,arm=='item')@w for k in range(0,len(vx),8192)])
            np.savez(work/f'{arm}.npz',w=w,mean=mean,sd=sd)
        pred=pred.astype('f4');val=val.astype('f4')
        assert len(val)==1389971 and np.isfinite(val).all() and np.isfinite(pred).all()
        hold[arm]=pred;np.save(work/f'hold-{arm}.npy',pred);np.save(work/f'val-{arm}.npy',val)
        info['arms'][arm]={'training_loss':loss,'screen_nuisance':nw.tolist(),
             'source':measure(pred,b),'screen_only':measure(extra(b)@nw,b),'source_plus_screen':measure(pred+extra(b)@nw,b)}
        print(arm,info['arms'][arm]['source']['all'],flush=True)
    for arm in ('sham','item'):
        a0=hold['real'][:,0]>hold['real'][:,1];c=hold[arm][:,0]>hold[arm][:,1]
        info['real_vs_'+arm]=dict(real_only=int((a0&~c).sum()),control_only=int((c&~a0).sum()))
    writer('training',info)


if __name__=='__main__':main()

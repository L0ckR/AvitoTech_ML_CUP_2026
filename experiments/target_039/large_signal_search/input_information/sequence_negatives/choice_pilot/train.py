"""Train a shared scorer independently on each competing item, with matched controls."""
import numpy as np
import torch
from torch import nn
from scipy.optimize import minimize
from scipy.special import softmax,logsumexp
from .data import WORK,NSTATIC,NF,write

SEED=42761
ARMS=('real','sham','item')


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.cat=nn.Embedding(128,8)
        self.net=nn.Sequential(nn.Linear(NF+8,64),nn.LayerNorm(64),nn.GELU(),
                               nn.Linear(64,32),nn.GELU(),nn.Linear(32,1))
        self.direct=nn.Linear(NF,1,bias=False)

    def forward(self,x,c):
        return (self.net(torch.cat((x,self.cat(c)),dim=-1))+self.direct(x)).squeeze(-1)


def screen_features(d):
    p=d['positions'].astype('f8');n=d['size'][:,None]
    return np.stack([np.log1p(p)/4,p/n,p==0,p==1,p==n-1,p==n-2,p==n-3,(p<5)&(n>16),p/n>.9],axis=2)


def nuisance(feat,y):
    def fun(w):
        score=feat@w
        loss=(logsumexp(score,axis=1)-score[np.arange(len(y)),y]).mean()
        g=softmax(score,axis=1);g[np.arange(len(y)),y]-=1
        return loss+.005*(w@w),np.einsum('ni,nij->j',g,feat)/len(y)+.01*w
    result=minimize(fun,np.zeros(feat.shape[2]),jac=True,method='L-BFGS-B')
    assert result.success
    return result.x


def targets(d):
    p=d['positions'];c=d['cat'];s=d['size']
    # Winner rank in logged screen order uses ID only to break actual repeated position.
    order=np.lexsort((d['items'],p),axis=1)
    winner=(order==0).argmax(axis=1)
    bins=np.c_[c,np.digitize(s,[24,50,120,180]),np.digitize(np.mean(p,axis=1),[2,5,10,20,40,80])]
    strata=np.unique(bins,axis=0,return_inverse=True)[1]
    rng=np.random.default_rng(SEED+212)
    control=winner.copy()
    for k in range(int(strata.max())+1):
        ids=rng.permutation(np.flatnonzero(strata==k))
        if len(ids)>1:control[ids]=np.roll(winner[ids],1)
    sham=order[np.arange(len(c)),control]
    assert np.array_equal(np.bincount(winner,minlength=4),np.bincount(control,minlength=4))
    return sham


def eval_choice(score,d,chosen):
    # Predictions stay in original [A,B1,B2,B3] order here.
    dr=score[:,0,None]-score[:,1:]
    higher=(d['positions'][:,1:]<d['positions'][:,0,None])
    result={}
    for tag,scope in [('all',np.ones(len(dr),bool)),('under24h',d['new_t']-d['old_t']<=86400),
                      ('under1h',d['new_t']-d['old_t']<=3600)]:
        z=dr[scope];p=score[scope];a=(z>0)+.5*(z==0);hi=higher[scope]
        lower=d['positions'][scope,1:]>d['positions'][scope,0,None]
        best=(p==p.max(axis=1,keepdims=True))
        result[tag]=dict(menus=len(p),pairs=z.size,pair_accuracy=float(a.mean()),
              higher_accuracy=float(a[hi].mean()) if hi.any() else None,
              lower_accuracy=float(a[lower].mean()) if lower.any() else None,
              higher_pairs=int(hi.sum()),lower_pairs=int(lower.sum()),
              first=float((best[:,0]/best.sum(axis=1)).mean()),
              nll=float((logsumexp(p,axis=1)-p[:,0]).mean()))
    return result


@torch.inference_mode()
def predict(model,x,category,item_only,mean,sd):
    score=[]
    for j in range(0,len(x),8192):
        z=(np.asarray(x[j:j+8192])-mean)/sd
        z=np.clip(z,-6,6).astype('f4')
        if item_only:z[...,NSTATIC:]=0
        score.append(model(torch.from_numpy(z),torch.as_tensor(category[j:j+8192].astype('i8'))).numpy())
    return np.concatenate(score)


def train(fit,hold,work,max_steps=None):
    work.mkdir(parents=True,exist_ok=True)
    x=fit['X'];c=np.repeat(fit['cat'][:,None],4,axis=1)
    mean=x.mean((0,1),dtype='f8').astype('f4');sd=np.maximum(x.std((0,1),dtype='f8'),.025).astype('f4')
    perm=np.argsort(np.random.default_rng(SEED+10).random((len(c),4)),axis=1)
    raw=np.take_along_axis(x,perm[:,:,None],axis=1)
    xn=torch.from_numpy(np.clip((raw-mean)/sd,-6,6))
    ct=torch.as_tensor(c.astype('i8'));sham=targets(fit)
    screen=screen_features(fit);info={};pred={}
    for arm in ARMS:
        torch.manual_seed(SEED);model=Model()
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
        target=sham if arm=='sham' else np.zeros(len(c),'i4')
        w=nuisance(screen,target);off=np.take_along_axis(screen@w,perm,axis=1)
        offset=torch.from_numpy(off.astype('f4'))
        y=torch.as_tensor((perm==target[:,None]).argmax(axis=1),dtype=torch.long)
        trainx=xn.clone() if arm=='item' else xn
        if arm=='item':trainx[...,NSTATIC:]=0
        all_loss=[];rng=np.random.default_rng(SEED+11)
        steps=0;frames=0
        budget=6*((len(c)+255)//256) if max_steps is None else max_steps
        while steps<budget:
            cum=0.;frame_count=0;model.train()
            ix=rng.permutation(len(c))
            for j in range(0,len(ix),256):
                use=ix[j:j+256];opt.zero_grad(set_to_none=True)
                s=model(trainx[use],ct[use])+offset[use]
                loss=nn.functional.cross_entropy(s,y[use]);loss.backward();opt.step()
                cum+=float(loss.detach())*len(use);frame_count+=len(use);steps+=1
                if steps==budget:break
            all_loss.append(cum/frame_count);frames+=frame_count
        model.eval()
        hs=predict(model,hold['X'],np.repeat(hold['cat'][:,None],4,axis=1),arm=='item',mean,sd)
        pred[arm]=hs
        torch.save(dict(state=model.state_dict(),mean=mean.tolist(),sd=sd.tolist(),NSTATIC=NSTATIC,NF=NF),work/f'{arm}.pt')
        np.save(work/f'hold-{arm}.npy',hs)
        info[arm]=dict(steps=steps,training_presentations=frames,epoch_loss=all_loss,nuisance_weights=w.tolist(),
                       hold=eval_choice(hs,hold,target),hold_with_screen_offset=eval_choice(hs+screen_features(hold)@w,hold,target))
        print(arm,info[arm]['hold']['all'],flush=True)
    # Absolute accuracy can exploit ordinary item features even when no personal signal survives.
    for other in ('sham','item'):
        b=pred[other][:,0,None]-pred[other][:,1:]
        a=pred['real'][:,0,None]-pred['real'][:,1:]
        info['real_to_'+other]={'wins_real_only':int(((a>0)&(b<=0)).sum()),'wins_other_only':int(((a<=0)&(b>0)).sum()),
                              'n_pairs':int(a.size),'menus':len(a)}
    info['n_train']=len(c);info['n_hold']=len(hold['uid']);info['sham_real_slot_agreement']=float(np.mean(sham==0))
    return info


def export(work=WORK):
    x=np.load(WORK/'val-X.npy',mmap_mode='r');cat=np.load(WORK/'val-cat.npy')
    for arm in ARMS:
        cp=torch.load(work/f'{arm}.pt',map_location='cpu',weights_only=True)
        m=Model();m.load_state_dict(cp['state']);m.eval()
        s=predict(m,x,cat,arm=='item',np.array(cp['mean'],'f4'),np.array(cp['sd'],'f4'))
        assert len(s)==1389971 and np.isfinite(s).all()
        tmp=work/f'partial-val-{arm}.npy';np.save(tmp,s);tmp.replace(work/f'val-{arm}.npy')


if __name__=='__main__':
    import sys
    torch.set_num_threads(3);torch.set_num_interop_threads(1)
    if 'export' in sys.argv:export()
    else:write('training',train(dict(np.load(WORK/'fit.npz')),dict(np.load(WORK/'hold.npz')),WORK))

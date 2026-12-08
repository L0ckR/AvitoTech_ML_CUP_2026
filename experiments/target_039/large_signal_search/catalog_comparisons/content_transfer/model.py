"""Train paired close/distant utility and the shared historical-anchor contrasts."""
import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from .stage import HERE,WORK

def save(name,data):(HERE/(name+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')

def native(p):
    meta=p['meta'];near=meta[:,5].astype('f8')-.5
    def aug(x):return np.column_stack((x,x*near[:,None])).astype('f8')
    g=aug(p['common'])
    a,b=meta[:,6:8].astype('f8').T
    pos=np.column_stack((np.log1p(np.maximum(a,0))-np.log1p(np.maximum(b,0)),np.tanh((a-b)/4.)))
    return np.column_stack((g,pos)),aug(p['real']),aug(p['sham'])

def estimate(x,y,offset=0.):
    scale=np.sqrt((x*x).mean(0)).clip(.01);a=x/scale
    def objective(w):
        v=offset+a@w
        loss=np.mean(np.logaddexp(0,v)-y*v)+.01*(w@w)
        return loss,a.T@(expit(v)-y)/len(y)+.02*w
    r=minimize(objective,np.zeros(a.shape[1]),jac=True,method='L-BFGS-B',options={'ftol':5e-13,'gtol':1e-8,'maxiter':180})
    assert r.success,r.message
    return r.x/scale

def accuracy(y,values,weights=None):
    sg=(2*y.astype('f8')-1)*values
    return float(np.average((sg>0)+.5*(sg==0),weights=weights))

def stats(y,ss,weights=None):
    sig=2*y.astype('i4')-1;g=ss['intrinsic']*sig
    return {k:dict(accuracy=accuracy(y,v,weights),logloss=float(np.average(np.logaddexp(0,-sig*v),weights=weights)),
                   fixed_vs_intrinsic=int(((v*sig>0)&(g<0)).sum()),lost_vs_intrinsic=int(((v*sig<0)&(g>0)).sum())) for k,v in ss.items()}

def predict(p,w):
    g,r,s=native(p);pos=g[:,-2:]@w['generic'][-2:]
    point=g[:,:-2]@w['generic'][:-2];return point,r@w['real'],s@w['sham'],pos

def training():
    source=np.load(WORK/'source.npz');validation=np.load(WORK/'blind.npz')
    meta=source['meta'];y=meta[:,3]
    assert np.all(meta[:,4]==1-y) and np.all(meta[::2,5]) and not np.any(meta[1::2,5])
    assert np.array_equal(meta[::2,0],meta[1::2,0]) and len(meta)==2*157226
    assert np.all(meta[:,1]<meta[:,2])
    g,r,s=native(source);wg=estimate(g,y);base=g@wg
    w={'generic':wg,'real':estimate(r,y,base),'sham':estimate(s,y,base)}
    out={};ids=np.unique(meta[:,1:3])
    for tag,p in [('train',source),('held_outcome_blind',validation)]:
        point,real,sham,pos=predict(p,w);m=p['meta'];fresh=(~np.isin(m[:,1:3],ids)).all(1)
        if tag!='train':assert not np.intersect1d(meta[:,8],m[:,8]).size
        def assess(mask):
            assert mask.any()
            y=m[mask,3];ss={k:v[mask] for k,v in dict(intrinsic=point,real=point+real,sham=point+sham,native_residual=real,sham_residual=sham).items()}
            return dict(n=int(mask.sum()),without_position=stats(y,ss),with_position=stats(y,{k:v+pos[mask] for k,v in ss.items()}))
        if tag=='train': masks={'close':m[:,5]>0,'distant':m[:,5]==0}
        else:masks={'all':np.ones(len(m),bool),'both_ids_new':fresh,'third_positive_below':m[:,10]>0,
                    'new_ids_third_positive_below':fresh&(m[:,10]>0),'two_histories':p['check'][:,0]>=2,
                    'new_ids_two_histories':fresh&(p['check'][:,0]>=2)}
        out[tag]={k:assess(s) for k,s in masks.items() if s.any()}
    save('source',out);np.savez(WORK/'weights.npz',**w)
    print({k:(v['n'],{q:round(r['accuracy'],6) for q,r in v['without_position'].items()}) for k,v in out['held_outcome_blind'].items()},flush=True)
    return w
if __name__=='__main__':training()

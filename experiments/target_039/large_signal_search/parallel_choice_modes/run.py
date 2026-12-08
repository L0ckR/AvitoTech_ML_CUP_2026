"""Learn distribution-level mixtures of fundamentally different sources of actual listing choices."""
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize,minimize_scalar
from scipy.special import softmax

from ..organic_choices.evaluate import baselines
from ..all_shards_boost.evaluate import measure, native, WORK as TREE
from ..choice_expert.evaluate import components, FIT_END,TUNE_END,ranked_metrics
from ..exact_covisits.recent.release import arrays,apply,depths,HERE as COV
from ..revisit_duels.evaluate import movement

HERE=Path(__file__).resolve().parent
FOLDER=Path('/tmp')
KEY=['feed_id','item_id']


def slate_softmax(values,st,n):
    numerator=np.exp(values-np.repeat(np.maximum.reduceat(values,st),n))
    return numerator / np.repeat(np.add.reduceat(numerator,st),n)


def prepare(raw,model):
    f,i=raw['feed_id'].to_numpy(),raw['item_id'].to_numpy()
    ref=raw.select(KEY)
    def read(path,cols):
        tab=pl.read_parquet(FOLDER/path,columns=KEY+cols).sort(KEY)
        assert tab.select(KEY).cast(ref.schema).equals(ref)
        return [tab[k].to_numpy().astype('f8') for k in cols]
    production=[read(k,['raw'])[0] for k in ('avito-observation-neural-039/validation.parquet','avito-cross-seed-latents-039/seed42-keys.parquet')]
    choice=read('avito-choice-expert/validation-predictions-equal-42-666.parquet',['direct'])[0]
    pair,pair_null=read('avito-item-pair-towers/neural2/val-scores2.parquet',['real_history_all','sham_history_all'])
    action,act_null=read('avito-view-escalation-pairs/val.parquet',['real','wrong'])
    neighbor,neighbor_null=read('avito-neighbor-choice-slates/val.parquet',['real','wrong'])
    term=np.load(TREE/'val/item.npy')
    assert np.array_equal(term,i)
    assert np.array_equal(np.repeat(np.load(TREE/'val/feed.npy'),np.diff(np.load(TREE/'val/offsets.npy'))),f)
    neural=np.load(FOLDER/'avito-full-list-sampling/importance-val.npy')
    tree=native('gpu-all512',np.load(TREE/'val/x.npy',mmap_mode='r'))
    shared=dict(incumbent=model,production=np.mean(production,axis=0),choice=choice,neural=neural,tree=tree)
    return dict(real=dict(shared,transition=pair,action=action,neighbor=neighbor),
                control=dict(shared,transition=pair_null,action=act_null,neighbor=neighbor_null))


def calibrate(raw,scale_fit,f,y):
    st,n=components(f);sf,nf=components(f[scale_fit])
    ylabel=y[scale_fit].astype(float)
    ylabel/=np.repeat(np.add.reduceat(ylabel,sf),nf)
    lp=[];temps={}
    for k,s in raw.items():
        assert np.isfinite(s).all()
        centered=s-np.repeat(np.add.reduceat(s,st)/n,n)
        std=centered[scale_fit].std().clip(.0001)
        x=centered[scale_fit]/std
        def nll(a):
            return -np.dot(ylabel,np.log(slate_softmax(x*a,sf,nf).clip(1e-200)))/len(sf)
        opt=minimize_scalar(nll,method='bounded',bounds=(0,8),options={'xatol':1e-6})
        assert opt.success
        temps[k]=float(opt.x/std)
        lp.append(np.log(slate_softmax(centered*temps[k],st,n).clip(1e-80)))
    return np.column_stack(lp),temps


def gate_features(lp,f,i,train):
    st,n=components(f)
    entropy=-np.add.reduceat(np.exp(lp)*lp,st,axis=0)/np.log(n.clip(2))[:,None]
    order=np.lexsort((i,-lp[:,0],f));r=np.empty(len(f),'i4');r[order]=np.arange(len(f))-np.repeat(st,n)+1
    in_top=[]
    for k in range(lp.shape[1]):
        ranked=np.lexsort((i,-lp[:,k],f))
        in_top.append(r[ranked[st]]<=5)
    xx=np.stack([np.broadcast_to(np.log(n[:,None]),entropy.shape),entropy,np.array(in_top).T],axis=2)
    avg=xx[train].mean(0);scale=xx[train].std(0).clip(.05)
    return np.concatenate([np.ones((*entropy.shape,1)),((xx-avg)/scale).clip(-5,5)],axis=2)


def fit_gate(lp,y,f,i,fit):
    st,n=components(f);idx=np.repeat(np.arange(len(n)),n)
    X=gate_features(lp,f,i,fit[st])
    target=(y>0)&fit
    rows=idx[target]; train_groups=fit[st];sz=int(train_groups.sum())
    prob=np.exp(lp[target]);weight=1./np.add.reduceat(y.astype(float),st)[rows]/sz
    def fit_shape(design):
        shape=design.shape[1:];size=np.prod(shape)
        def fun(vec):
            mat=vec.reshape(shape)
            logits=(design*mat[None,:,:]).sum(2);g=softmax(logits,axis=1)
            joint=g[rows]*prob
            pred=joint.sum(1).clip(1e-100)
            grad_row=(g[rows]-joint/pred[:,None])*weight[:,None]
            grad=np.einsum('ne,ned->ed',grad_row,design[rows])
            cost=-weight@np.log(pred)
            pen=np.ones_like(mat)*.0007;pen[:,0]=.00001
            return cost+.5*(pen*mat**2).sum(),(grad+pen*mat).ravel()
        x=np.zeros(shape);x[0,0]=2.
        opt=minimize(fun,x.ravel(),jac=True,method='L-BFGS-B',bounds=[(-14.,14.)]*size,
                     options={'ftol':1e-13,'gtol':2e-7,'maxiter':600})
        assert opt.success,opt.message
        g=softmax((design*opt.x.reshape(shape)[None,:,:]).sum(2),axis=1)
        mixed=np.einsum('ij,ij->i',np.exp(lp),g[idx])
        np.testing.assert_allclose(np.add.reduceat(mixed,st),1,atol=2e-8)
        return np.log(mixed).astype('f4'),dict(parameters=opt.x.reshape(shape).tolist(),mean_weights=g[train_groups].mean(0).tolist())
    gated,gw=fit_shape(X);constant,cw=fit_shape(X[:,:,:1])
    return gated,constant,gw,cw


def geometric(lp,y,f,train):
    p=lp[train];ff=f[train];s,n=components(ff);z=y[train].astype(float)
    z/=np.repeat(np.add.reduceat(z,s),n)
    def loss(w):
        pred=slate_softmax(p@w,s,n)
        return -z@np.log(pred.clip(1e-100))/len(s),p.T@(pred-z)/len(s)
    k=p.shape[1]
    result=minimize(loss,np.ones(k)/k,jac=True,method='SLSQP',bounds=[(0.,1.)]*k,
                    constraints=[dict(type='eq',fun=lambda w: w.sum()-1,jac=lambda w:np.ones(k))],
                    options={'ftol':1e-10,'maxiter':150})
    assert result.success,result.message
    return (lp@result.x).astype('f4'),result.x.tolist()


def main():
    raw,allow,_,archive,_=baselines()
    f,i,t,y,u=[raw[k].to_numpy() for k in (*KEY,'timestamp','target','user_id')]
    keys,old,new=arrays('val')
    assert keys.cast(raw.select(KEY).schema).equals(raw.select(KEY))
    base=apply(archive['choice_release'],old,new,f,json.loads((COV/'submission.json').read_text())['calibration'])
    st,n=components(f);cut=int(np.median(t[st][allow[st]]))
    fit=allow&(t>cut)
    temp=allow&(t<=cut)&~np.isin(u,np.unique(u[fit&(u>0)]))
    groups=prepare(raw,base)
    scores={};models={};capacity={}
    for tag,source in groups.items():
        lp,temperatures=calibrate(source,temp,f,y)
        gate,constant,gw,cw=fit_gate(lp,y,f,i,fit)
        scores[tag+'_gate']=gate;scores[tag+'_constant']=constant
        gm,ww=geometric(lp,y,f,fit);scores[tag+'_geometric']=gm
        models[tag]=dict(source_names=list(source),temperatures=temperatures,
                         gate=gw,constant=cw,geometric=ww)
        if tag=='real':
            for wave,mask in (('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)):
                ff,ii,yy=f[mask],i[mask],y[mask];before,bt=ranked_metrics(base[mask],ff,ii,yy)
                ranks=depths(base[mask],ff,ii,yy)
                reachable=np.zeros(len(ff),bool)
                options=[before]
                sources={}
                for k,values in source.items():
                    v=values[mask];rv=depths(v,ff,ii,yy)
                    nd,top=ranked_metrics(v,ff,ii,yy)
                    promoted=(ranks>30)&(rv<=10)&(yy>0);reachable|=promoted
                    sources[k]=dict(ndcg=float(nd.mean()),deep_to_top10=int(promoted.sum()))
                    options.append(nd)
                capacity[wave]=dict(experts=sources,total_deep=int(((ranks>30)&(yy>0)).sum()),
                                    reached_by_any=int(reachable.sum()),best_whole_list_known=float((np.max(options,axis=0)-before).mean()))
    waves=measure(raw,base,scores)
    for w,m in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        waves[w]['contrasts']={k:movement(scores['real_gate'],v,f,i,y,m) for k,v in
                              dict(base=base,constant=scores['real_constant'],permuted=scores['control_gate'],geometric=scores['real_geometric']).items()}
    receipt=dict(temperature_feeds=int(temp[st].sum()),weight_feeds=int(fit[st].sum()),models=models,waves=waves,capacity=capacity)
    (HERE/'results.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print({w:v['contrasts'] for w,v in waves.items()},flush=True)

if __name__=='__main__': main()

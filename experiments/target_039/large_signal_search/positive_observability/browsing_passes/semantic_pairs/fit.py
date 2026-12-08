"""Fit public-offset grouped choice probabilities; only pair intercepts can change."""
import numpy as np
from scipy.optimize import minimize
from .data import ARCHIVE,WORK,save
from ....metric_calibrated_training.policy.method import segment_indices
from ....target_guided_updates.evaluate import assess,compare,official_scorer

ARMS=('full','basic','sham')
GRID=(0.,.125,.25,.5,1.,2.)


def predict_pair(X,fit,weight):
    xx=X[fit].astype('f8')
    mean=xx.mean(0);std=np.maximum(xx.std(0),.04);mean[0]=0;std[0]=1
    xx=np.clip((xx-mean)/std,-5,5)
    gi,pi,target,ungrouped,menu_weight=weight
    n=len(ungrouped);reg=.08
    def objective(w):
        v=xx@w;p=pi*np.exp(v);norm=ungrouped+np.bincount(gi,weights=p,minlength=n)
        f=(menu_weight@np.log(norm)-target@v)/n+.5*reg*(w@w)
        grad=xx.T@(menu_weight[gi]*p/norm[gi]-target)/n+reg*w
        return f,grad
    r=minimize(objective,np.zeros(xx.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':150,'gtol':1e-8,'ftol':1e-12})
    assert r.success
    scores=np.clip((X-mean)/std,-5,5)@r.x
    return scores,dict(penalty=reg,steps=r.nit,rms=float(np.sqrt(np.mean(scores[fit]**2))),loss=float(r.fun),
                       gradient_max=float(np.max(abs(r.jac))),coef=r.x.tolist(),mean=mean.tolist(),scale=std.tolist())


def pair_order(sc,base,y,groups,a,b,subset,changed=None):
    # All models are ranked on exactly the SAME true pairs, even if their trained maps differ.
    val=np.logaddexp(sc[a],sc[b]);ref=np.logaddexp(base[a],base[b]);t=(y[a]+y[b])>0
    ix=np.flatnonzero(subset[groups]&(True if changed is None else changed))
    st=np.r_[0,1+np.flatnonzero(np.diff(groups[ix])),len(ix)]
    new=[];old=[];top=[];oldtop=[];loss=[];loss_ref=[]
    for l,r in zip(st[:-1],st[1:]):
        rows=ix[l:r];yy=t[rows]
        if np.all(yy) or not yy.any():continue
        s=val[rows];ori=ref[rows]
        for values,ranks,acc,ce in [(s,new,top,loss),(ori,old,oldtop,loss_ref)]:
            sign=values[yy,None]-values[~yy][None,:];ranks.append(np.mean((sign>0)+.5*(sign==0)))
            highest=values==values.max();acc.append(yy[highest].mean())
            ce.append(np.logaddexp.reduce(values)-values[yy].mean())
    return dict(menus=len(new),auc=float(np.mean(new)),base_auc=float(np.mean(old)),
                top1_hit=float(np.mean(top)),base_top1_hit=float(np.mean(oldtop)),
                paired_ce=float(np.mean(loss)),base_paired_ce=float(np.mean(loss_ref)))


def main():
    z=dict(np.load(WORK/'val.npz'));d=dict(np.load(ARCHIVE))
    f,i,b,y,off=(d[k] for k in ('f','i','b','y','off'));sz=np.diff(off);gg=z['g'];a=z['a'];true=z['b'];fake=z['fake']
    train=d['fit'];sel=train[gg];fi=np.repeat(np.arange(len(sz)),sz);target=np.add.reduceat(y,off[:-1])
    discount=1/np.log2(np.arange(2,y.max()+2+int(target.max())))
    ideal=np.r_[0,discount.cumsum()][target]
    mass=np.exp(b-np.repeat(np.maximum.reduceat(b,off[:-1]),sz)).astype('f8')
    total=np.add.reduceat(mass,off[:-1]);unit=mass/total[fi]
    local=np.cumsum(train)-1;gi=local[gg[sel]];n=np.count_nonzero(train);weights=target[train]/np.maximum(ideal[train],1)
    predictions={};fitlog={};out={}
    for k in ARMS:
        h=fake if k=='sham' else true
        X=z['sham_x'] if k=='sham' else z['x'][:,:int(z['basic_n'])] if k=='basic' else z['x']
        pi=(unit[a]+unit[h])[sel];t=(y[a]+y[h])[sel]/np.maximum(ideal[gg[sel]],1)
        ung=np.maximum(1.-np.bincount(gi,weights=pi,minlength=n),0.)
        correction,meta=predict_pair(X,sel,(gi,pi,t,ung,weights))
        row=np.zeros(len(y),'f8');row[a]=correction;row[h]=correction;predictions[k]=row;fitlog[k]=meta
    save('weights',fitlog);np.savez(WORK/'val-scores.npz',**predictions)
    pools={p:segment_indices(off,np.flatnonzero(d[p]))[0] for p in ('cal','early','late')}
    judge=official_scorer()
    refs={p:assess(b[v],f[v],i[v],y[v],judge) for p,v in pools.items()}
    def metric(k,p,w):
        r=pools[p]
        s=(b[r].astype('f8')+predictions[k][r]*w).astype('f4')
        return assess(s,f[r],i[r],y[r])
    cal={k:[float((metric(k,'cal',w)['ndcg']-refs['cal']['ndcg']).mean()) for w in GRID] for k in ARMS}
    dose=GRID[int(np.argmax(cal['full']))]
    for p in ('early','late'):
        r=pools[p];wave={'baseline':float(refs[p]['ndcg'].mean())}
        for label,w in [('selected',dose),('fixed_half',.5),('native',1.)]:
            scores={k:metric(k,p,w) for k in ARMS}
            arm={k:dict(ndcg=float(v['ndcg'].mean()),**compare(v,refs[p],y[r])) for k,v in scores.items()}
            for k in ('basic','sham'):arm['full_vs_'+k]=compare(scores['full'],scores[k],y[r])
            if label in ('native','selected'):
                arm['pair_order']={k:pair_order(b+predictions[k]*w,b,y,gg,a,true,d[p]) for k in ARMS}
                arm['pair_order_exchangeable']={k:pair_order(b+predictions[k]*w,b,y,gg,a,true,d[p],fake!=true) for k in ARMS}
            wave[label]=arm
        out[p]=wave
    save('ranking',{'grid':GRID,'selected':dose,'cal':cal,'waves':out})
    print(dose,{k:v['selected']['full']['delta'] for k,v in out.items()},flush=True)

if __name__=='__main__':main()

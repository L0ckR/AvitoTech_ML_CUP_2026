"""Does corroborated change in a previous cross-buyer transition move official positives?"""
import numpy as np
from scipy.optimize import minimize
from .data import WORK,ARCHIVE,write,hash64
from .flow import PERIODS,LEVELS
from ..target_guided_updates.evaluate import assess,compare,official_scorer


GRID=(0.,1/8,1/4,1/2,1.,2.)


def objective_predict(x,ref,target,ptr,fit):
    x=x.astype('f8');sz=np.diff(ptr);nf=len(sz);g=np.repeat(np.arange(nf),sz);w=1/(nf*sz[g])
    tr=x[fit];mu=w@tr;sd=np.sqrt(w@((tr-mu)**2)).clip(.06,None)
    tr=np.clip((tr-mu)/sd,-5,5);base=ref[fit]
    k=np.add.reduceat(target[fit],ptr[:-1]).astype('i4');discount=np.r_[0,np.cumsum(1/np.log2(np.arange(1,k.max()+1)+1))]
    y=target[fit]/discount[k[g]];mass=np.add.reduceat(y,ptr[:-1])
    def fn(beta):
        z=base+tr@beta;hi=np.maximum.reduceat(z,ptr[:-1]);e=np.exp(z-hi[g]);den=np.add.reduceat(e,ptr[:-1])
        l=((hi+np.log(den))@mass-z@y)/nf
        return l+.01*(beta@beta),tr.T@(e/den[g]*mass[g]-y)/nf+.02*beta
    sol=minimize(fn,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'ftol':1e-12,'gtol':1e-7})
    assert sol.success
    return np.clip((x-mu)/sd,-5,5)@sol.x,sol.x.tolist()


def pairs(d,coverage):
    f,off,y,i,b=[d[k] for k in ('f','off','y','i','b')]
    result=[]
    for st,en in zip(off[:-1],off[1:]):
        sz=en-st;base=b[st:en];ids=i[st:en];gold=y[st:en]>0;use=coverage[st:en]
        order=np.lexsort((ids,-base))
        hi=np.flatnonzero(gold[order])
        plus,minus=hi[:,None],hi[:,None]+np.array([-5,-4,-3,-2,-1,1,2,3,4,5])
        plus=np.broadcast_to(plus,minus.shape);ok=(minus>=0)&(minus<sz);l,r=order[plus[ok]],order[minus[ok]]
        ok=(~gold[r])&(use[l]|use[r]);l,r=l[ok],r[ok]
        if not len(l):result.append((-1,-1));continue
        support=use[l]&use[r]
        key=hash64(ids[l].astype('u8')*np.uint64(2**32)+ids[r].astype('u8')+40125)
        h=np.lexsort((key,~support))[0];result.append((st+l[h],st+r[h]))
    return np.array(result)


def main():
    d=dict(np.load(ARCHIVE));vals=np.load(WORK/'values.npz');off=d['off'];n=np.diff(off);g=np.repeat(np.arange(len(n)),n)
    f,i,b,y=[d[k] for k in ('f','i','b','y')];train=d['fit'][g];ptr=np.r_[0,n[d['fit']].cumsum()]
    sets={phase:np.flatnonzero(d[phase][g]) for phase in ('fit','cal','early','late')};judge=official_scorer()
    refs={p:assess(b[r],f[r],i[r],y[r],judge) for p,r in sets.items() if p!='fit'}
    result={}
    for win in PERIODS:
        mats=[vals[lev+'_'+win] for lev in LEVELS]
        x=np.column_stack([m[:,j] for m in mats for j in (2,3,5)]);ds={};coeff={}
        for arm,v in [('static',x),('real',np.column_stack([x,*[m[:,0] for m in mats]])),('sham',np.column_stack([x,*[m[:,1] for m in mats]]))]:
            ds[arm],coeff[arm]=objective_predict(v,b,y,ptr,train)
        ds['real']-=ds['static'];ds['sham']-=ds['static']
        for k,v in ds.items():ds[k]=v-np.repeat(np.add.reduceat(v,off[:-1])/n,n)
        def rank(p,k,a,verify=False):
            r=sets[p];s=b[r] if a==0 else (b[r].astype('f8')+a*ds[k][r]).astype('f4')
            return assess(s,f[r],i[r],y[r],judge if verify else None)
        cal={k:[0. if a==0 else float((rank('cal',k,a)['ndcg']-refs['cal']['ndcg']).mean()) for a in GRID] for k in ds}
        dose={k:GRID[int(np.argmax(c))] for k,c in cal.items()}
        out=dict(cal=cal,dose=dose,coef=coeff,periods={});ab=pairs(d,np.maximum(mats[0][:,5],mats[1][:,5])>0)
        for p in ('fit','cal','early','late'):
            sel=(ab[:,0]>=0)&d[p];l,r=ab[sel,0],ab[sel,1]
            pair={}
            for k,q in [('public',b),('static',ds['static']),('real_increment',ds['real']),('sham_increment',ds['sham']),
                        ('real_full_score',b+dose['real']*ds['real']),('sham_full_score',b+dose['real']*ds['sham'])]:
                plus=q[l]-q[r];pair[k]=dict(correct=int((plus>0).sum()),wrong=int((plus<0).sum()),tied=int((plus==0).sum()))
            wave=dict(pairs=pair,pair_feeds=len(l))
            if p!='fit':
                for z,alpha in [('own',None),('real_weight',dose['real']),('unit',1.)]:
                    new={k:rank(p,k,dose[k] if alpha is None else alpha,z=='own' and k=='real') for k in ds}
                    wave[z]={k:dict(ndcg=v['ndcg'].mean(),**compare(v,refs[p],y[sets[p]])) for k,v in new.items()}
                    wave[z]['real_vs_sham']=compare(new['real'],new['sham'],y[sets[p]])
            out['periods'][p]=wave
        result[win]=out
        print(win,dose,[(p,out['periods'][p]['own']['real']['delta']) for p in ('early','late')],flush=True)
    write('official',result)
if __name__=='__main__':main()

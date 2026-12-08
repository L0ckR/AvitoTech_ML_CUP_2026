"""OOF pair probabilities, a locked calibration dose, and full official rank outcomes."""
import numpy as np
from scipy.special import expit
from .data import WORK,ARCHIVE,write
from ..target_guided_updates.evaluate import assess,compare,official_scorer


GRID=(0.,1/32,1/16,1/8,1/4,1/2,1.,2.)


def predict(base,L,R,edge,alpha,slots):
    s=base.copy()
    if alpha==0:return s
    v=alpha*edge.astype('f8')
    if slots:
        swap=base[L].astype('f8')-base[R].astype('f8')+v<0
        s[L[swap]],s[R[swap]]=base[R[swap]],base[L[swap]]
    else:
        s[L]=(base[L].astype('f8')+.5*v).astype('f4');s[R]=(base[R].astype('f8')-.5*v).astype('f4')
    return s


def main():
    d=dict(np.load(ARCHIVE));p=dict(np.load(WORK/'pairs.npz'));v=np.load(WORK/'votes.npy')
    L,R,G=[p[k] for k in ('left','right','g')];f,i,b,y=[d[k] for k in ('f','i','b','y')]
    gr=np.repeat(np.arange(len(d['off'])-1),np.diff(d['off']));joint=y[L]!=y[R];gap=b[L]-b[R]
    support=v[:,2]>=8
    arms=dict(real=v[:,0],sham=v[:,1],stratum=v[:,6],real_beyond_stratum=v[:,0]-v[:,6],
              sham_beyond_stratum=v[:,1]-v[:,6],real_minus_sham=v[:,0]-v[:,1])
    tmp={k:np.flatnonzero(m) for k,m in ((ph,d[ph][gr]) for ph in ('fit','cal','early','late'))}
    judge=official_scorer();refs={ph:assess(b[rr],f[rr],i[rr],y[rr],judge) for ph,rr in tmp.items()}
    def measure(ph,k,alpha,slots=False,verify=False):
        if not alpha:return refs[ph]
        rr=tmp[ph];res=predict(b,L,R,arms[k],alpha,slots)
        return assess(res[rr],f[rr],i[rr],y[rr],judge if verify else None)
    calibration={}
    for tag,slots in [('global',False),('swap',True)]:
        for k in arms:
            calibration[tag+'_'+k]=[0 if not a else (measure('cal',k,a,slots)['ndcg']-refs['cal']['ndcg']).mean() for a in GRID]
    weights={key:GRID[int(np.argmax(vals))] for key,vals in calibration.items()}
    result=dict(public=.3727161009,grid=GRID,weights=weights,calibration=calibration,periods={})
    for ph,rr in tmp.items():
        m=d[ph][G];sup=m&support;eligible=m&joint;act=eligible&support;goal=y[L];yy=y[rr]
        qs={k:v[sup,j] for k,j in [('donors',2),('effective_donors',3),('nearest_similarity',4),('weighted_similarity',5)]}
        coverage={k:{'q10':np.quantile(q,.1),'median':np.median(q),'q90':np.quantile(q,.9)} for k,q in qs.items() if len(q)}
        coverage.update(pairs=int(m.sum()),supported_pairs=int(sup.sum()),opposite_pairs=int(eligible.sum()),
                        supported_opposite=int(act.sum()),supported_feeds=len(np.unique(G[sup])))
        out=dict(base=refs[ph]['ndcg'].mean(),coverage=coverage,pair_probabilities={},arms={},contrasts={})
        for scope,ok in [('all_discordant',eligible),('supported',act),('supported_top20',act&(p['rank']<=20))]:
            metrics={}
            for k,add in [('base',np.zeros(len(gap))),*arms.items()]:
                delta=gap[ok].astype('f8')+add[ok];q=expit(delta);t=goal[ok];win=delta>0;baseline=gap[ok]>0
                metrics[k]=dict(n=len(q),correct=int(((delta>0)&(t==1)|(delta<0)&(t==0)).sum()),ties=int((delta==0).sum()),
                      accuracy=float(np.mean(np.where(delta==0,.5,win==t))),brier=np.mean((q-t)**2),
                      logloss=float(np.mean(np.logaddexp(0,delta)-delta*t)),base_fixed=int(((baseline!=t)&(win==t)).sum()),
                      base_spoiled=int(((baseline==t)&(win!=t)).sum()))
            out['pair_probabilities'][scope]=metrics
        for tag,slots in [('global',False),('swap',True)]:
            cache={}
            def get(k,a):
                if not a:return refs[ph]
                if (k,a) not in cache:cache[k,a]=measure(ph,k,a,slots,k=='real' and a==weights[tag+'_'+k] and ph in ('early','late'))
                return cache[k,a]
            for k in arms:
                wt=weights[tag+'_'+k];fixed=weights[tag+'_real']
                resultrow={}
                for name,a in [('own',wt),('primary',fixed),('unit',1.)]:
                    rank=get(k,a); resultrow[name]=dict(ndcg=rank['ndcg'].mean(),alpha=a,**compare(rank,refs[ph],yy))
                out['arms'][tag+'_'+k]=resultrow
            for real,sham in [('real','sham'),('real','stratum'),('real_beyond_stratum','sham_beyond_stratum')]:
                wt=weights[tag+'_'+real];ws=weights[tag+'_'+sham];cp={}
                for name,a,s in [('own',wt,ws),('same',wt,wt),('unit',1.,1.)]:
                    cp[name]=compare(get(real,a),get(sham,s),yy)
                out['contrasts'][tag+'_'+real+'__'+sham]=cp
        result['periods'][ph]=out
    write('official',result)
    print(weights,flush=True)
    for ph,q in result['periods'].items():
        print(ph,'brier',[(a,round(q['pair_probabilities']['supported'][a]['brier'],6)) for a in ('base','real','sham')],
              'ndcg',[(a,q['arms']['global_'+a]['own']['delta']) for a in ('real','sham','stratum')],flush=True)
if __name__=='__main__':main()

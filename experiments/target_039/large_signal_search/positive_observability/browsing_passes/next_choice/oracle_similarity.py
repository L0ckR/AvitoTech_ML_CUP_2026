"""Compare the observed-choice teacher with simple similarities to the same revealed item."""
import json

import numpy as np
from scipy.optimize import minimize

from .data import ARCHIVE, WORK, HERE, parts, Shard, vectors, candidate
from ....target_guided_updates.evaluate import assess, compare, components, official_scorer

GRID=[0,1/16,1/8,1/4,1/2]


def main():
    z=dict(np.load(WORK/'val.npz'));d=dict(np.load(ARCHIVE))
    f,i,b,y,off=[d[k] for k in ('f','i','b','y','off')];n=np.diff(off)
    valid=z['valid'];seeds=z['seed'][valid]
    bank=vectors('val');q=np.zeros((len(f),4),'f4')
    checked=0
    for part in parts('val'):
        sh=Shard('val',part)
        for m,j in enumerate(np.searchsorted(f[off[:-1]],sh.feed)):
            if not valid[j]: continue
            rows=np.arange(off[j],off[j+1]);a=z['seed'][j]-off[j]
            lo,hi=sh.offset[m:m+2];ss=np.argsort(sh.iid[lo:hi])
            np.testing.assert_array_equal(sh.iid[lo+ss],i[rows])
            c=candidate(sh,m,ss,bank);same=c['cat']==c['cat'][a]
            q[rows,0]=c['u']@c['u'][a]
            q[rows,1]=same
            q[rows,2]=-np.abs(c['pct']-c['pct'][a]).mean(1)
            q[rows,3]=q[rows,0]*same
            checked+=1
    assert checked==valid.sum()
    mask=np.repeat(valid,n);mask[seeds]=False
    f1,i1,b1,y1=f[mask],i[mask],b[mask],y[mask]
    st,size=components(f1)
    def center(u):
        return u-np.repeat(np.add.reduceat(u,st)/size,size)
    fit=np.repeat(d['fit'][valid],size);cal=np.repeat(d['cal'][valid],size)
    scales=np.stack([center(q[mask,k].astype('f8')) for k in range(4)],axis=1)
    w0=np.repeat(1/size,size)[fit];w0/=w0.sum()
    meanrms=np.sqrt(w0@(center(b1.astype('f8'))[fit]**2))
    sd=np.maximum(np.sqrt(w0@(scales[fit]**2)),.01)
    x=scales/sd
    zz=x[fit];base=b1[fit].astype('f8');target=y1[fit]
    st0,n0=components(f1[fit]);count=np.add.reduceat(target,st0)
    t=target/np.repeat(count,n0)
    def cost(v):
        s=base+zz@v;s-=np.repeat(np.maximum.reduceat(s,st0),n0)
        e=np.exp(s);den=np.add.reduceat(e,st0)
        return (np.log(den).sum()-t@s)/len(n0)+.05*v@v, zz.T@(e/np.repeat(den,n0)-t)/len(n0)+.1*v
    opt=minimize(cost,np.zeros(4),jac=True,method='L-BFGS-B')
    assert opt.success
    inputs=dict(source=center(z['observed_real'][mask].astype('f8')),cosine=x[:,0],category=x[:,1],
                attributes=x[:,2],combined=x@opt.x)
    # Test whether the source-trained relation adds anything beyond all four observable similarities.
    inputs['residual_source']=inputs['source']-x@np.linalg.solve(x[fit].T@(w0[:,None]*x[fit])+.001*np.eye(4),x[fit].T@(w0*inputs['source'][fit]))
    result={'cal':{},'waves':{},'conditional_randomized_fit_groups':len(n0),'combined_coeff':opt.x.tolist()}
    for k,v in inputs.items():
        factor=meanrms/max(.0001,np.sqrt(w0@(v[fit]**2)))
        inputs[k]=v*factor
        curve=[float(assess((b1[cal]+a*inputs[k][cal]).astype('f4'),f1[cal],i1[cal],y1[cal])['ndcg'].mean()) for a in GRID]
        result['cal'][k]=dict(curve=curve,weight=GRID[np.argmax(curve)],scale=float(factor))
    judge=official_scorer()
    for name in ('early','late'):
        m=np.repeat(d[name][valid],size);ff,ii,yy=f1[m],i1[m],y1[m]
        baseline=assess(b1[m],ff,ii,yy,judge)
        estimates={}
        for k,v in inputs.items():
            a=result['cal'][k]['weight']
            estimates[k]=assess((b1[m]+a*v[m]).astype('f4'),ff,ii,yy,judge)
        result['waves'][name]=dict(eligible=len(baseline['ndcg']),
            vs_base={k:compare(e,baseline,yy) for k,e in estimates.items()},
            source_vs_other={k:compare(estimates['source'],estimates[k],yy) for k in ('cosine','combined')})
    (HERE/'oracle-similarity.json').write_text(json.dumps(result,indent=2)+'\n')
    print({k:{a:round(m['delta'],6) for a,m in v['vs_base'].items()} for k,v in result['waves'].items()})

if __name__=='__main__':
    main()

"""One descriptive within-feed decision conditional on pre-existing score and witnesses."""
import json
import numpy as np
from ....sequential_transducer.context_readout.fit import make_baseline
from ....target_guided_updates.evaluate import FIT_END,TUNE_END,components
from ...recent.evaluate import arrays
from .stage import HERE,WORK,ar

def main():
    d,b,fit,_=make_baseline();z=ar(WORK,'features')
    _,old,recent=arrays('val');cat=np.load(WORK/'query.npz')['category']
    f,i,t,y=[d[k] for k in ['f','i','t','y']]
    st,n=components(f);wave=np.where(fit[st],0,np.where(d['prior'][st],1,np.where(t[st]>TUNE_END,3,np.where(t[st]>FIT_END,2,-1))))
    assert np.all((t[st][wave==2]>FIT_END))
    free=~(old|recent|(z[:,0]>0))&(z[:,1]>=2)&(z[:,2]>=2)
    sameonly=(z[:,9]>0)&(z[:,10]==0);split=z[:,11]>0
    r={};names=('fit','prior','early','late')
    for j,(a,l) in enumerate(zip(st,n)):
        if wave[j]<0:continue
        ix=np.arange(a,a+l)
        order=ix[np.lexsort((i[ix],-b[ix]))]
        # Geometric pair selection does not look at real/sham scores.
        p=[];q=[]
        for gap in (1,2,3):p.extend(order[:-gap]);q.extend(order[gap:])
        p=np.asarray(p,dtype='i4');q=np.asarray(q,dtype='i4')
        okay=(y[p]!=y[q])&(cat[p]==cat[q])&(old[p]==old[q])&(recent[p]==recent[q])
        p=p[okay];q=q[okay]
        for kind,m in [('unseen_semantic',free[p]&free[q]),
                       ('literal_vs_same_donor_only',(split[p]&sameonly[q])|(sameonly[p]&split[q])),
                       ('literal_vs_other_matched',split[p]!=split[q])]:
            choices=np.flatnonzero(m)
            if not choices.size:continue
            gaps=b[p[choices]]-b[q[choices]]
            k=choices[np.lexsort((i[q[choices]],i[p[choices]],gaps))[0]]
            u,v=p[k],q[k]
            if y[u]==0:u,v=v,u
            val={}
            if kind=='unseen_semantic':
                val.update(real=z[u,5]-z[v,5],sham=z[u,6]-z[v,6])
            else:
                val.update(real=z[u,11]-z[v,11],sham=z[u,14]-z[v,14])
            val.update(base=b[u]-b[v])
            rec=r.setdefault(names[wave[j]],{}).setdefault(kind,{'feeds':0,'scores':{}})
            rec['feeds']+=1
            for name,x in val.items():
                w=rec['scores'].setdefault(name,[0,0,0])
                w[0 if x>0 else (1 if x==0 else 2)]+=1
    (HERE/'choices.json').write_text(json.dumps(r,indent=2)+'\n')
    print({p:r[p] for p in ('early','late')})
if __name__=='__main__':main()

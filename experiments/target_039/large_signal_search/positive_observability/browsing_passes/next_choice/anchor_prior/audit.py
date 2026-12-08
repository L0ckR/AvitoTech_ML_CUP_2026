"""Independently integrate the frozen native head using Python/NumPy at all six priors."""
import json
import numpy as np
from .priors import HERE,WORK,SOURCE,ARCHIVE,NAMES,priors,save
from ..data import candidate,Shard,parts,vectors
from ..infer import NC,model_logits,replacements

def main():
    d=np.load(ARCHIVE);off=d['off'];f=d['f'][off[:-1]];ids=d['i'];b=d['b']
    beta=json.loads((HERE/'temperatures.json').read_text());model=np.load(SOURCE/'model.npz')
    out=np.load(WORK/'scores.npy',mmap_mode='r');operator=np.zeros((len(NAMES),3))
    sample=set(np.random.default_rng(198023).choice(len(f),48,replace=False));n=0;count=0;bank=vectors('val')
    for part in parts('val'):
        sh=Shard('val',int(part))
        for g,t in enumerate(sh.feed):
            j=int(np.searchsorted(f,t))
            if j not in sample:continue
            r=np.arange(off[j],off[j+1]);sz=len(r)
            order=np.argsort(sh.iid[sh.offset[g]:sh.offset[g+1]],kind='stable')
            np.testing.assert_array_equal(sh.iid[sh.offset[g]+order],ids[r]);cc=candidate(sh,g,order,bank)
            anchor=np.arange(sz);q=np.exp(b[r].astype('f8')-b[r].max());q/=q.sum();alt=replacements(anchor,cc['cat'],b[r],ids[r])
            raw=model_logits(cc,anchor,model);pr,top=priors(b[r].astype('f8'),ids[r],beta)
            if sz<2:continue
            for k in range(3):
                lr=raw['real'] if k<2 else raw['sham'];m=np.empty_like(lr,dtype='f8')
                for a in anchor:
                    keep=anchor!=a;z=lr[a].copy() if k==0 else lr[alt[a]].copy()
                    if k>0:z[alt[a]]=lr[a,alt[a]]
                    s=np.exp(z.astype('f8'));m[a,keep]=s[keep]/(q[keep]@s[keep]);m[a,a]=0
                for v in range(len(pr)):
                    x=np.empty(sz)
                    for c in anchor:
                        good=anchor!=c;weights=pr[v,good].copy()
                        if weights.sum()==0:weights[anchor[good]==top[1]]=1
                        x[c]=np.log((weights@m[good,c])/(weights@(1/(1-q[good]))))
                    operator[v,k]=max(operator[v,k],abs(x-out[v,k,r]).max())
            n+=1;count+=sz
    assert operator.max()<1e-5
    save('raw-audit',dict(menus=n,candidates=count,maximum_errors_by_prior_and_arm=dict(zip(NAMES,operator.tolist()))))
if __name__=='__main__':main()

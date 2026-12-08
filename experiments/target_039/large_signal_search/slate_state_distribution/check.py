"""Independent NumPy replay of sampled C++ features and both real training targets."""
import json
import numpy as np
from .run import PACK,WORK,HERE,RAW_TRAIN,RAW_VAL,embeddings


def feature(i,d,bank):
    a,b=d['offset'][i:i+2];n=b-a
    def vectors(ix):
        x=bank[np.maximum(ix,0)].astype(float)
        x[ix<0]=0
        return x/np.maximum(np.linalg.norm(x,axis=1)[:,None],1.)
    c=vectors(d['cand_idx'][a:b])
    ix=d['hist_idx'][i,:d['hist_n'][i]];h=vectors(ix);nz=h.any(1);hc=d['hcat'][i,:len(ix)]
    u=d['user'][i].astype(float);u/=max(1.,np.linalg.norm(u))
    means=[]
    for lo,hi in [(0,8),(8,32),(32,128),(128,256)]:
        hh=h[lo:hi][nz[lo:hi]];means.append(hh.mean(0) if len(hh) else np.zeros(128))
    recent=np.zeros((4,128));recent[:min(len(h),4)]=h[:4]
    same=np.zeros(n);frac=np.zeros(n)
    for j,k in enumerate(d['cat'][a:b]):
        ok=hc==k;frac[j]=ok.sum()/max(1,len(h));q=h[ok&nz]
        if len(q):same[j]=q.mean(0)@c[j]
    last=c@recent.T
    z=np.column_stack([c@u,c@c.mean(0),c@np.stack(means).T,last,same,frac,last.max(1)])
    raw=d['raw'][a:b]
    x=np.column_stack([z,z*z,z[:,0,None]*z[:,1:13],z[:,11,None]*z[:,2:6],*[v for k in range(5) for v in (raw[:,k],raw[:,k]**2,raw[:,k]*z[:,0])]])
    centered=x-x.mean(0)
    y=None
    if 'next_user' in d:
        v=d['next_user'][i].astype(float);v/=max(1.,np.linalg.norm(v))
        t=v-u*(u@v);norm=np.linalg.norm(t)
        t=t/max(norm,.12) if norm>=1e-5 else t*0
        g=8*c@t;exp=np.exp(g)
        y=np.column_stack([g-g.mean(),exp/exp.mean()-1])
    return centered,y


def main():
    out={}
    for split,mx in [('train',20000),('val',14000)]:
        keys='offset cand_idx hist_idx hist_n user cat hcat raw'.split()
        if split=='train':keys+=['next_user']
        with np.load(PACK/f'{split}.npz') as f:d={k:f[k] for k in keys}
        bank=embeddings(RAW_TRAIN if split=='train' else RAW_VAL)
        x=np.load(WORK/f'{split}-features.npy',mmap_mode='r')
        y=np.load(WORK/'teachers.npy',mmap_mode='r') if split=='train' else None
        errs=[];quant=[];tar=[];n=0
        for i in np.random.default_rng(92731).choice(mx,24,replace=False):
            a,b=d['offset'][i:i+2];xx,yy=feature(i,d,bank)
            errs.append(abs(x[a:b]-xx).max());quant.append(abs(x[a:b]-xx.astype('f2').astype(float)).max())
            if yy is not None:tar.append(abs(yy-y[a:b]).max())
            n+=b-a
        out[split]={'slates':len(errs),'rows':int(n),'max_feature_error_after_fp16_store':float(max(errs)),
                    'max_vs_independent_fp16_rounded':float(max(quant)),'max_target_error':float(max(tar)) if tar else None}
        assert max(errs)<.0011 and (not tar or max(tar)<3e-4)
    (HERE/'replay.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out,flush=True)


if __name__=='__main__':main()

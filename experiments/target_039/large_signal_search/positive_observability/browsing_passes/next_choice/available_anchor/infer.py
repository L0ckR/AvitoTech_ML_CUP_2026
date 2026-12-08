"""Pre-show history anchor transport, on every original candidate of every official feed."""
from collections import defaultdict,deque
import numpy as np

from .fit import WORK,NC,NR,write
from ..data import ARCHIVE,Shard,parts,vectors,candidate,normalize,hash64


K=4
RECENCY=np.array([1,.5,.25,.125],dtype='f8')
CHANNELS=['real','donor','donor_supported_real','old','old_supported_real','sham_model','cosine']
KEYS=[f'{v}{n}' for v in CHANNELS for n in (1,4)]+['ordinary']


def anchors(split,keys):
    cols=('hid','hidx','hcat','htype','hsource')
    allv={k:np.zeros((len(keys),128),dtype='i4' if k in ('hid','hidx') else 'i1') for k in cols}
    uid=np.zeros(len(keys),'i4');t=uid.copy();n=uid.copy();seen=np.zeros(len(keys),bool)
    for part in parts(split):
        sh=Shard(split,part);rows=np.searchsorted(keys,sh.feed);np.testing.assert_array_equal(keys[rows],sh.feed)
        assert not seen[rows].any();seen[rows]=True
        uid[rows],t[rows],n[rows]=sh.uid,sh.timestamp,sh.hlen
        for k in cols:allv[k][rows]=getattr(sh,k)
    assert seen.all()
    # Nearest earlier feeds supply an independent user's historical item with the same
    # exact ordered action code, category, and the same known-vector status.
    db=defaultdict(lambda:deque(maxlen=96))
    order=np.lexsort((keys,t));bound=np.r_[0,np.flatnonzero(np.diff(t[order]))+1,len(t)]
    own=np.full((len(keys),K),-1,'i4');don=own.copy();old=own.copy()
    ids=allv['hid'];idx=allv['hidx'];cat=allv['hcat'];ty=allv['htype'];src=allv['hsource']
    for a,b in zip(bound[:-1],bound[1:]):
        for rr in order[a:b]:
            for j in range(min(K,n[rr])):
                if ids[rr,j]<=0:continue
                own[rr,j]=128*rr+j
                bucket=db[(cat[rr,j],ty[rr,j],src[rr,j],idx[rr,j]>=0)]
                for peer,v in reversed(bucket):
                    if peer!=uid[rr] and ids.flat[v] not in ids[rr,:n[rr]]:
                        don[rr,j]=v;break
                allow=np.flatnonzero((ids[rr,8:n[rr]]>0)&(ids[rr,8:n[rr]]!=ids[rr,j])&
                      (cat[rr,8:n[rr]]==cat[rr,j])&((idx[rr,8:n[rr]]>=0)==(idx[rr,j]>=0)))+8
                if len(allow):
                    exact=allow[(ty[rr,allow]==ty[rr,j])&(src[rr,allow]==src[rr,j])]
                    old[rr,j]=128*rr+int((exact if len(exact) else allow)[0])
        for rr in order[a:b]:
            if uid[rr]<=0:continue
            for j in range(min(K,n[rr])):
                if ids[rr,j]>0:
                    db[(cat[rr,j],ty[rr,j],src[rr,j],idx[rr,j]>=0)].append((uid[rr],128*rr+j))
    ok=don>=0;who=np.maximum(don,0)//128
    assert np.all((t[who]<t[:,None])[ok]) and np.all((uid[who]!=uid[:,None])[ok])
    return allv,dict(own=own,donor=don,old=old),n


def feature(c,unit,ac,au):
    sim=unit@c['u'].T
    same=(ac[:,None]==c['cat'][None,:]).astype('f4'); u=c['user'][None,:]
    x=np.stack((sim,sim**2,np.maximum(sim-.5,0),np.maximum(sim-.8,0),same,same*sim,
                sim*u,sim*au[:,None],same*u,same*c['share'][None,:]),axis=2)
    assert x.shape[2]==NR
    return sim,x


def transport(base,logits,active,depth):
    rows=np.flatnonzero(active[:depth])
    if not len(rows):return np.zeros(len(base),'f4')
    if len(rows)==1:return logits[rows[0]]
    sub=logits[rows].astype('f8');logbase=base.astype('f8')-np.max(base)
    lp=logbase-np.log(np.exp(logbase).sum())
    lz=np.logaddexp.reduce(lp[None,:]+sub,axis=1)
    w=RECENCY[rows]; w=w/w.sum()
    return np.logaddexp.reduce(np.log(w[:,None])+sub-lz[:,None],axis=0)


def values(split,f,i,base,off):
    model=np.load(WORK/'model.npz');keys=f[off[:-1]]
    meta,pack,hlen=anchors(split,keys);bank=vectors(split)
    out={k:np.zeros(len(f),'f4') for k in KEYS}; seen=np.zeros(len(keys),bool)
    for part in parts(split):
        sh=Shard(split,part)
        for g,feed in enumerate(sh.feed):
            j=np.searchsorted(keys,feed); assert keys[j]==feed and not seen[j];seen[j]=True
            r=slice(off[j],off[j+1]);sl=slice(sh.offset[g],sh.offset[g+1]);ss=np.argsort(sh.iid[sl],kind='stable')
            ids=sh.iid[sl][ss];np.testing.assert_array_equal(i[r],ids)
            c=candidate(sh,g,ss,bank)
            out['ordinary'][r]=np.clip((c['static']-model['plain_center'][:18])/model['plain_scale'][:18],-6,6)@model['plain_coef'][:18]
            all_anchor=np.concatenate([v[j] for v in pack.values()]);known=np.unique(all_anchor[all_anchor>=0])
            if not len(known):continue
            hidx=meta['hidx'].ravel()[known];hc=meta['hcat'].ravel()[known];hi=meta['hid'].ravel()[known]
            unit=normalize(bank[hidx.clip(0)]);unit[hidx<0]=0;au=unit@normalize(sh.user[g])
            sim,feat=feature(c,unit,hc,au); mats={'cosine':sim}
            for arm in ('real','sham'):
                xx=np.clip((feat-model[arm+'_center'][NC:])/model[arm+'_scale'][NC:],-6,6)
                mats[arm]=xx@model[arm+'_coef'][NC:]
            for mat in mats.values():
                # Center relative to nonself candidates, on the same menu. Source removed A.
                legal=ids[None,:]!=hi[:,None]
                mu=(mat*legal).sum(axis=1)/np.maximum(legal.sum(axis=1),1)
                mat-=mu[:,None].astype('f4');mat[~legal]=0
            look={k:np.searchsorted(known,np.maximum(v[j],known[0])) for k,v in pack.items()}
            for tag,source,where,needs in [('real','real','own','own'),('donor','real','donor','donor'),
                    ('donor_supported_real','real','own','donor'),('old','real','old','old'),
                    ('old_supported_real','real','own','old'),('sham_model','sham','own','own'),('cosine','cosine','own','own')]:
                value=mats[source][look[where]]
                for depth in (1,4):out[tag+str(depth)][r]=transport(base[r],value,pack[needs][j]>=0,depth)
    assert seen.all() and all(np.isfinite(x).all() for x in out.values())
    np.savez(WORK/(split+'-anchors.npz'),feed=keys,hlen=hlen,**pack)
    np.savez(WORK/(split+'-scores.npz'),**out)
    return out


def main():
    d=np.load(ARCHIVE);values('val',d['f'],d['i'],d['b'],d['off'])
if __name__=='__main__':main()

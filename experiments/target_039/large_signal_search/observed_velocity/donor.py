"""Find a different buyer's previously observed update matching age, rotation size, category and current state."""
import json
from collections import defaultdict
import numpy as np
from .data import WORK,HERE,CUT,normalize


def dot(a,b):return np.einsum('ij,ij->i',a,b)

def tangent(endpoint,at):return endpoint-dot(endpoint,at)[:,None]*at

def transport(vector,source,target):return vector-(dot(vector,target)/(1+dot(source,target)).clip(.01))[:,None]*(source+target)

def angles(a,data,idx):
    ans=np.empty(len(idx),'f4');prev=data['prev'][idx];age=(data['time'][idx]-a['time'][prev])/86400
    for s in range(0,len(idx),8192):
        k=slice(s,s+8192);ans[k]=dot(normalize(data['vec'][idx[k]]),normalize(a['vec'][prev[k]]))
    return ans,age

def main():
    with np.load(WORK/'train.npz') as f:a=dict(f)
    source=np.flatnonzero(a['fit']&(a['prev']>=0));source=source[np.argsort(a['time'][source],kind='stable')];cos,age=angles(a,a,source);moving=cos<.99999;source=source[moving];age=age[moving];cos=cos[moving];ts=a['time'][source];v=normalize(a['vec'][source]);rng=np.random.default_rng(9174)
    def types(cat,days,c):
        age=np.digitize(days,[.1,.3,.8,1.6,3.,6.,10.]);angle=np.digitize(1-c,[.012,.035,.075,.14,.26,.45]);small=age*8+angle
        return [small+100*(cat.astype('i4')+1),small,angle]
    skeys=types(a['cat'][source],age,cos);lists=[]
    for key in skeys:
        order=np.argsort(key,kind='stable');l=np.r_[0,np.flatnonzero(np.diff(key[order]))+1,len(order)];lists.append({key[order[i]]:order[i:j] for i,j in zip(l[:-1],l[1:])})
    stats={}
    for split in ('train','val','test'):
        if split=='train':g=a
        else:
            with np.load(WORK/f'{split}.npz') as f:g=dict(f)
        ok=g['prev']>=0
        if split=='train':ok&=~a['excluded']
        ix=np.flatnonzero(ok);c,days=angles(a,g,ix);ix=ix[c<.99999];days=days[c<.99999];c=c[c<.99999];keys=types(g['cat'][ix],days,c)
        chosen=np.full(len(ix),-1,'i4');sim=np.full(len(ix),-2.,'f4')
        for level,key in enumerate(keys):
            missing=np.flatnonzero(chosen<0);sort=missing[np.argsort(key[missing],kind='stable')];ends=np.r_[0,np.flatnonzero(np.diff(key[sort]))+1,len(sort)]
            for left,right in zip(ends[:-1],ends[1:]):
                if left==right:continue
                rows=sort[left:right];pool=lists[level].get(key[rows[0]]);
                if pool is None:continue
                for offset in range(0,len(rows),384):
                    subs=rows[offset:offset+384];tidx=ix[subs];upper=np.searchsorted(ts[pool],g['time'][tidx],side='left');available=upper>0;subs=subs[available];tidx=tidx[available];upper=upper[available]
                    if not len(subs):continue
                    positions=(rng.random((len(subs),48))*upper[:,None]).astype('i4');candidates=pool[positions];vs=np.einsum('ij,ikj->ik',normalize(g['vec'][tidx]),v[candidates]);vs[a['uid'][source[candidates]]==g['uid'][tidx,None]]=-2
                    best=np.argmax(vs,axis=1);r=np.arange(len(subs));z=vs[r,best];valid=z> -1.1;chosen[subs[valid]]=source[candidates[r[valid],best[valid]]];sim[subs[valid]]=z[valid]
        dest=np.full(len(g['uid']),-1,'i4');dest[ix]=chosen;good=chosen>=0;assert np.all(a['time'][chosen[good]]<g['time'][ix[good]]);assert np.all(a['uid'][chosen[good]]!=g['uid'][ix[good]])
        np.save(WORK/f'{split}-donor.npy',dest);stats[split]=dict(moving=len(ix),with_donor=int(good.sum()),median_donor_current_cos=float(np.median(sim[good])),median_age_days=float(np.median(days)),median_old_current_cos=float(np.median(c)))
    (HERE/'donors.json').write_text(json.dumps(stats,indent=2)+'\n');print(stats,flush=True)

if __name__=='__main__':main()

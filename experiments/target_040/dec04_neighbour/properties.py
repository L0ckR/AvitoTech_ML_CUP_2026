"""Estimate which listing properties similar, separately logged shoppers selected."""
import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.cluster import MiniBatchKMeans

from ..dec04_native.panel import FLAT, OUT as NATIVE
from ..dec04_signal.semantic import bank
from ..dec04_signal.competition import load, normalized

OUT=NATIVE.parent/'dec04_neighbour'
PANEL=NATIVE/'panel-context-gaps.npz'


def gather(off,n):
    return np.arange(n.sum()) + np.repeat(off-(np.cumsum(n)-n),n)


def stats(x,start,n):
    return (np.add.reduceat(x,start,axis=0) / n[:,None]).astype('f4')


def variable(split,ids,selector=None):
    tab=pl.read_parquet(FLAT/split/'feeds.parquet')[ids]
    numbers=[load(split,f'cand_f{i}') for i in range(1,6)]
    ci=load(split,'cand_emb_idx'); cc=load(split,'cand_category_id')
    hi=load(split,'hist_emb_idx'); us=load(split,'user_emb')
    emb=bank(split)
    y=load(split,'cand_target') if split=='train' else None
    pos=load(split,'cand_pos') if split=='train' else None
    sizes=tab['M'].to_numpy().astype('i8')
    offsets=tab['cand_off'].to_numpy(); ho=tab['hist_off'].to_numpy()
    hs=tab['H'].to_numpy()
    for j in range(0,len(ids),256):
        sl=slice(j,j+256); n=sizes[sl]
        start=n.cumsum()-n
        group=np.repeat(np.arange(len(n)),n); rows=gather(offsets[sl],n)
        cat=cc[rows].astype('i4')
        item_index=ci[rows]
        item=normalized(emb[np.maximum(0,item_index)])
        item[item_index<0]=0
        user=normalized(us[ids[sl]])
        h=hs[sl].clip(0,20).astype('i8')
        hirows=gather(ho[sl],h)
        hist=np.zeros((len(n),128),'f4')
        if len(hirows):
            ix=hi[hirows]
            he=normalized(emb[np.maximum(ix,0)]); he[ix<0]=0
            nonempty=np.flatnonzero(h)
            hist[nonempty]=stats(he,np.cumsum(h[nonempty])-h[nonempty],h[nonempty])
        unit_hist=normalized(hist)
        query_cat=np.bincount(group*54+cat,minlength=len(n)*54).reshape(len(n),54).astype('f4')/n[:,None]
        query=np.column_stack([.70*user,.45*unit_hist,.45*np.sqrt(query_cat)]).astype('f4')
        dots=[np.einsum('ij,ij->i',item,u[group]) for u in (user,unit_hist)]
        x=np.column_stack([v[rows] for v in numbers]+dots+[np.log1p(query_cat[group,cat]*n[group])]).astype('f4')
        x=np.nan_to_num(x,nan=0,posinf=0,neginf=0)
        x-=stats(x,start,n)[group]
        x=(x/np.maximum(np.sqrt(stats(x*x,start,n))[group],1e-4)).clip(-4,4)
        # Within-category comparisons target the hardest part of the task.
        catgroup=group*54+cat
        count=np.bincount(catgroup,minlength=len(n)*54).clip(1)
        means=np.column_stack([np.bincount(catgroup,weights=x[:,k],minlength=len(count))/count for k in range(x.shape[1])])
        within=x-means[catgroup].astype('f4')
        x=np.column_stack([x,np.abs(x)-.75,within,x[:,0]*x[:,3],x[:,0]*x[:,4],x[:,5]*x[:,6]]).astype('f4')
        x-=stats(x,start,n)[group]
        if y is None:
            yield j,query,x,n,group
        else:
            label=y[rows].astype('f4')
            # Contrast each click with candidates on adjacent source display positions.
            slot=pos[rows].astype('i4')
            bins=np.digitize(slot,[1,3,7,13,22,36,55,80,120,165,220])
            end=np.repeat(np.maximum.reduceat(slot,start),n)
            terminal=((end>=30)&(slot==end))|((end<=30)&(slot==end-2))
            b=(group*12+bins)*2+terminal
            counts=np.bincount(b,minlength=len(n)*24)
            clicks=np.bincount(b,weights=label,minlength=len(counts))
            mass=np.add.reduceat(label,start).clip(1)
            raw=np.add.reduceat(x*label[:,None],start,axis=0)/mass[:,None]
            equal=label-clicks[b]/counts[b]
            corr=np.add.reduceat(x*equal[:,None],start,axis=0)/mass[:,None]
            yield j,query,np.column_stack([raw,corr]).astype('f4'),mass


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with np.load(PANEL) as p:
        ids=p['roster'][p['adapted']]
    qparts=[]; resp=[]; obs=[]
    for j,q,r,w in variable('train',ids):
        qparts.append(q);resp.append(r);obs.append(w)
        if j%32768==0:print('profiles',j,len(ids),flush=True)
    q=np.concatenate(qparts); r=np.concatenate(resp); obs=np.concatenate(obs)
    rng=np.random.default_rng(411)
    chosen=rng.choice(len(q),16384,replace=False)
    km=MiniBatchKMeans(n_clusters=128,n_init=1,max_iter=25,random_state=411,batch_size=1024)
    km.fit(q[chosen])
    cells=km.predict(q)
    buckets=[np.flatnonzero(cells==k) for k in range(128)]
    for split in ('val','test'):
        meta=pl.read_parquet(FLAT/split/'feeds.parquet')
        buf=[]; collected=[]; counts=[]
        # Dense nearest-neighbour comparisons are grouped by their nearest coarse centroid.
        for j,v,x,n,group in variable(split,np.arange(len(meta))):
            d=km.transform(v)
            probe=np.argpartition(d,4,axis=1)[:,:4]
            order=np.argsort(d[np.arange(len(v))[:,None],probe],axis=1)
            probe=np.take_along_axis(probe,order,axis=1)
            dim=x.shape[1]
            logits=np.empty((len(x),7),dtype='f4')
            means={}
            for i,adj in enumerate(probe):
                near=np.concatenate([buckets[a] for a in adj])
                match=q[near]@v[i]
                best=np.argpartition(-match,128)[:128]
                best=best[np.argsort(-match[best])]
                rr=r[near[best]]
                weight=np.exp(12*(match[best]-match[best[0]]))
                profiles=[np.average(rr[:k],axis=0,weights=weight[:k]) for k in (16,128)]
                start,end=np.searchsorted(group,[i,i+1]); a=x[start:end]
                span=slice(start,end)
                logits[span,0]=a@profiles[0][:dim];logits[span,1]=a@profiles[0][dim:]
                logits[span,2]=a@profiles[1][:dim];logits[span,3]=a@profiles[1][dim:]
                logits[span,4]=a[:,16:24]@profiles[1][dim+16:dim+24]
                logits[span,5]=a[:,:5]@profiles[1][dim:dim+5]
                if adj[0] not in means: means[adj[0]]=r[buckets[adj[0]]].mean(0)
                logits[span,6]=a@means[adj[0]][dim:]
            collected.append(logits)
            if j%8192==0:print(split,j,len(meta),flush=True)
        a=np.concatenate(collected)
        assert np.isfinite(a).all() and len(a)==meta['M'].sum()
        np.save(OUT/f'{split}-features.npy',a)
    (OUT/'profile.json').write_text(json.dumps(dict(source_feeds=len(ids),features=7,neighbors=[16,128],probe_centers=4,balanced='slot x terminal x feed',survey='strict internal 20% detector, equally sized length strata'),indent=2)+'\n')

if __name__=='__main__': main()

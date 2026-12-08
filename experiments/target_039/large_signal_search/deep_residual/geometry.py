"""Label-free geometry of buyer preference relative to alternatives actually present."""
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy.linalg import eigh

from ..episode_return.train import Codebook
from ..equality_groups.rank import lookup
from ..market.graph import RAW_VAL

HERE = Path(__file__).resolve().parent
WORK = Path('/tmp/avito-deep-residual')
SOURCE = Path('/tmp/avito-forecast-state-full/val.npz')
ENTITY = Path('/tmp/avito-f2-entity')
READ = ('feed','offset','item','cat','cand_idx','user','hist_idx','hist_item','hcat','hist_mask','hist_repeat')
STATE = {}
AXES = ('radius', 'radius_relative', 'axis1_product', 'axis234_product', 'orthogonal_alignment',
        'orthogonal_cosine', 'leverage', 'axis1_share')
NEIGHBORS = ('log_peers', 'cosine_radius', 'buyer_margin', 'local_buyer_angle',
             'incoming_k_fraction', 'reciprocal_fraction', 'local_history_angle')
ALLOC = ('log_history_support','soft_choice_lift','weighted_wins_lift','superiority','recent_minus_old')
NAMES = ['geo_vector_known','geo_buyer_known','geo_entity_known','geo_sid_share_cat','geo_entity_share_cat',
         'geo_sid_share_entity','geo_topic_demand_over_supply']
for prefix,names in [('slate',AXES),('category',AXES),('cat_knn',NEIGHBORS),('f2_knn',NEIGHBORS),
                     ('cat_event',ALLOC),('f2_event',ALLOC)]:
    NAMES.extend([f'geo_{prefix}_{name}' for name in names])


def unit(x):
    return x / np.maximum(np.linalg.norm(x,axis=-1,keepdims=True), 1e-8)


def signed_cos(x,v):
    return (x*v).sum(-1) / np.maximum(np.linalg.norm(x,axis=-1)*np.linalg.norm(v,axis=-1), 1e-7)


def axis_features(q, u, buyer_known):
    n=len(q)
    result=np.zeros((n,len(AXES)),np.float32)
    if n<2:
        return result
    mean=q.mean(0)
    x=q-mean
    v=u-mean
    r2=np.einsum('ij,ij->i',x,x)
    trace=r2.mean()
    if trace<1e-6:
        return result
    result[:,0]=np.sqrt(r2)
    result[:,1]=r2/trace
    # Four dimensions are shared by the wide PCA feature even when a slate is short.
    d=min(4,n-1)
    gram=x@x.T if n<=x.shape[1] else x.T@x
    w,axes=eigh(gram,subset_by_index=[len(gram)-d,len(gram)-1],check_finite=False)
    w=w[::-1].clip(0)
    axes=axes[:,::-1]
    valid=w>max(1e-6,1e-6*w[0])
    w=w[valid]
    axes=axes[:,valid]
    if not len(w):
        return result
    if n<=x.shape[1]:
        axes=(x.T@axes)/np.sqrt(w)
    xp=x@axes
    vp=v@axes
    result[:,6]=(xp*xp/(w/n+0.05*trace)).sum(1)
    result[:,7]=w[0]/(n*trace)
    if buyer_known:
        products=xp*vp
        result[:,2]=products[:,0]
        result[:,3]=products[:,1:].sum(1)
        outside=(x@v)-products.sum(1)
        result[:,4]=outside
        remain_q=np.maximum(r2-np.einsum('ij,ij->i',xp,xp),0)
        remain_u=max(float(v@v-vp@vp),0)
        denom=np.sqrt(remain_q*remain_u)
        result[:,5]=np.divide(outside,denom,out=np.zeros(n,np.float32),where=denom>1e-4).clip(-1,1)
    return result


def neighborhoods(q,u,buyer_known,hcenter,mask,similarity):
    n=len(q)
    count=mask.sum(1)
    k=min(4,n)
    indices=np.argsort(-np.where(mask,similarity,-2),axis=1,kind='stable')[:,:k]
    used=np.arange(k)[None,:]<count[:,None]
    denom=used.sum(1).clip(1)
    neighbor=(q[indices]*used[:,:,None]).sum(1)/denom[:,None]
    margin=q-neighbor
    edges=np.zeros_like(mask)
    np.put_along_axis(edges,indices,used,axis=1)
    sim=np.take_along_axis(similarity,indices,axis=1)
    z=np.column_stack((np.log1p(count),1-(sim*used).sum(1)/denom,
        margin@u if buyer_known else np.zeros(n),
        signed_cos(margin,u-neighbor) if buyer_known else np.zeros(n),
        edges.sum(0)/denom,(edges&edges.T).sum(1)/denom,
        signed_cos(margin,hcenter-neighbor) if hcenter is not None else np.zeros(n)))
    z[count==0]=0
    return z


def history_allocation(sim, eligible, comparable, age):
    n=len(sim)
    output=np.zeros((n,len(ALLOC)),np.float32)
    if not len(age):
        return output
    weight=np.exp2(-age.astype(np.float32)/24)
    columns=eligible.any(0)
    if not columns.any():
        return output
    scores=sim[:,columns]
    can=eligible[:,columns]
    weight=weight[columns]
    age=age[columns]
    count=can.sum(0)
    threshold=np.where(can,scores,-2).max(0)
    mass=np.where(can,np.exp(16*(scores-threshold)),0)
    soft=mass/mass.sum(0)
    # Exact semantic duplicates share winning credit, independently of item ID or array ordering.
    peak=can & (scores==threshold)
    win=peak/peak.sum(0)
    historic=can@weight
    uniform=can@(weight/count)
    baseline=(scores*can).sum(0)/count
    advantage=np.where(can,scores-baseline,0)
    output[:,0]=np.log1p(historic)
    output[:,1]=np.log((soft@weight+0.04)/(uniform+0.04))
    output[:,2]=np.log((win@weight+0.04)/(uniform+0.04))
    output[:,3]=advantage@weight / np.maximum(historic,1e-6)
    fresh=weight*(age<12)
    stale=weight*(age>=12)
    wf=can@fresh; ws=can@stale
    output[:,4]=np.where((wf>0)&(ws>0),advantage@fresh/wf.clip(1e-6)-advantage@stale/ws.clip(1e-6),0)
    output[(~comparable)|(historic==0)]=0
    return output


def one(feednum, shuffle=None):
    a=STATE
    left,right=a['offset'][feednum:feednum+2]
    order=np.arange(left,right)
    if shuffle is not None:
        order=shuffle.permutation(order)
    order=order[np.argsort(a['item'][order],kind='stable')]
    item,cat,ix,ent,node=(a[key][order] for key in ('item','cat','cand_idx','current_entity','current_node'))
    buyer=a['user'][feednum].astype(np.float32)
    hs=(a['hist_mask'][feednum]&~a['hist_repeat'][feednum]&(a['hist_item'][feednum]>0)&(a['hist_idx'][feednum]>=0))
    age=np.flatnonzero(hs)[:96]
    hi=a['hist_idx'][feednum,age]
    hc=a['hcat'][feednum,age]
    he=a['hist_entity'][feednum,age]
    hn=a['hist_node'][feednum,age]
    v=a['vectors'][np.concatenate((ix.clip(0),hi))].astype(np.float32)
    v[:len(ix)][ix<0]=0
    v=np.concatenate((v,buyer[None,:]))
    v=unit(v)
    b=a['basis']
    v=unit(v-(v@b)@b.T)
    q,h,u=v[:len(ix)],v[len(ix):-1],v[-1]
    buyer_known=bool(np.any(buyer))
    qok=(ix>=0)&q.any(1)
    hok=h.any(1)
    h,hc,he,hn,age=(x[hok] for x in (h,hc,he,hn,age))
    w=np.exp2(-age.astype(np.float32)/24)
    hcenter=(w@h)/w.sum() if len(h) else None
    catmask=(cat[:,None]==cat)&(cat[:,None]>=0)
    entmask=(ent[:,None]==ent)&(ent[:,None]>0)
    nodemask=(node[:,None]==node)&(node[:,None]>=0)
    count_cat=catmask.sum(1).clip(1)
    count_ent=entmask.sum(1).clip(1)
    share=nodemask.sum(1)/count_cat
    cat_history=((cat[:,None]==hc)&(cat[:,None]>=0))@w
    node_history=((node[:,None]==hn)&(node[:,None]>=0))@w
    demand=np.where((node>=0)&(cat_history>0),np.log((node_history+0.1)/(cat_history*share+0.1)),0)
    simple=np.column_stack((qok,np.full(len(q),buyer_known),ent>0,share,
                (entmask&catmask).sum(1)/count_cat,(entmask&nodemask).sum(1)/count_ent,demand))
    whole=np.zeros((len(q),len(AXES)),np.float32)
    whole[qok]=axis_features(q[qok],u,buyer_known)
    categories=np.zeros_like(whole)
    for k in np.unique(cat[qok]):
        subset=(cat==k)&qok
        categories[subset]=axis_features(q[subset],u,buyer_known)
    similarity=q@q.T
    comp=qok[:,None]&qok
    np.fill_diagonal(comp,False)
    neighbors=[neighborhoods(q,u,buyer_known,hcenter,group&comp,similarity) for group in (catmask,entmask)]
    sim=q@h.T
    history=[history_allocation(sim,(groups[:,None]==past)&(groups[:,None]>=lowest)&qok[:,None],
                               qok,age) for groups,past,lowest in ((cat,hc,0),(ent,he,1))]
    out=np.column_stack((simple,whole,categories,*neighbors,*history)).astype(np.float32)
    assert out.shape==(len(q),len(NAMES)) and np.isfinite(out).all()
    return item,out


def chunk(bounds):
    start,stop=bounds
    items,x=zip(*(one(i) for i in range(start,stop)))
    return start,stop,np.concatenate(items),np.concatenate(x)


def load():
    with np.load(SOURCE) as z:
        data={k:z[k] for k in READ}
    with np.load(ENTITY/'basis.npz') as z:
        data['basis']=np.ascontiguousarray(z['U'],dtype=np.float32)
    book=Codebook(RAW_VAL)
    data['vectors']=book.vec
    with np.load(ENTITY/'refined.npz') as z:
        ids,group,conf=(z[k] for k in ('ids','group','confidence'))
    with np.load(ENTITY/'cold_val.npz') as z:
        pred=z['label'][:,0].copy(); prob=z['prob'][:,0].copy()
    for prefix,items,ix,cat in [('current','item','cand_idx','cat'),('hist','hist_item','hist_idx','hcat')]:
        shape=data[items].shape
        items,ix,cat=(data[k].reshape(-1) for k in (items,ix,cat))
        ent=np.zeros(len(ix),np.int32)
        node=np.full(len(ix),-1,np.int32)
        for i in range(0,len(ix),65536):
            s=slice(i,i+65536)
            e=lookup(items[s],ids,group,conf)[0]
            ok=(e==0)&(ix[s]>=0)&(prob[ix[s].clip(0)]>=.8)
            ent[s]=np.where(ok,pred[ix[s].clip(0)],e)
            node[s]=book.nodes(ix[s],cat[s])
        data[prefix+'_entity']=ent.reshape(shape)
        data[prefix+'_node']=node.reshape(shape)
    return data


def main():
    start=time.monotonic()
    WORK.mkdir(parents=True,exist_ok=True)
    STATE.update(load())
    print('loaded',time.monotonic()-start,flush=True)
    offsets=STATE['offset']; feeds=STATE['feed']; n=len(STATE['item'])
    out=np.empty((n,len(NAMES)),np.float32)
    keys=np.empty_like(STATE['item'])
    bounds=[(a,min(a+48,len(feeds))) for a in range(0,len(feeds),48)]
    with mp.get_context('fork').Pool(5) as pool:
        for k,(first,last,items,x) in enumerate(pool.imap_unordered(chunk,bounds)):
            s=slice(offsets[first],offsets[last]); keys[s]=items; out[s]=x
            if k%60==0:
                print(k+1,len(bounds),round(time.monotonic()-start),flush=True)
    rng=np.random.default_rng(40993)
    # Stratify on cardinality to cover short, medium and long slates.
    replay=np.concatenate([rng.choice(b,size=min(16,len(b)),replace=False)
               for b in np.array_split(np.argsort(np.diff(offsets)),5)])
    max_err=0.0
    for j in replay:
        ids,x=one(j,rng); s=slice(offsets[j],offsets[j+1])
        np.testing.assert_array_equal(ids,keys[s])
        delta=float(np.max(np.abs(out[s]-x))); max_err=max(max_err,delta)
        np.testing.assert_allclose(out[s],x,atol=2e-6,rtol=2e-6)
    frame=pl.DataFrame({'feed_id':np.repeat(feeds,np.diff(offsets)), 'item_id':keys,
                        **{name:out[:,j] for j,name in enumerate(NAMES)}})
    other=pl.read_parquet('/tmp/avito-episode-return/candidates.parquet',columns=['feed_id','item_id']).sort('feed_id','item_id')
    np.testing.assert_array_equal(frame['item_id'],other['item_id'])
    np.testing.assert_array_equal(frame['feed_id'],other['feed_id'])
    assert frame.select(pl.struct('feed_id','item_id').n_unique()).item()==n
    final=WORK/'geometry.parquet'
    temp=WORK/f'.geometry-{os.getpid()}.parquet'
    frame.write_parquet(temp,compression='zstd');os.replace(temp,final)
    report={'n_feeds':len(feeds),'n_candidates':n,'columns':NAMES,'input_fields':READ,
            'full_keys_match_official_candidate_map':True,
            'candidate_permutation_replay':{'feeds':len(replay),'seed':40993,'max_absolute_error':max_err},
            'missing_definition':'Undefined geometry is zero. Support and vector flags are provided. Unknown f2 groups never match.',
            'projection':'All vector operations use unit directions in the orthogonal complement of the training-only f2 mean basis; PCA is local to the current feed or category, never pooled across validation feeds.',
            'basis_dimension':int(STATE['basis'].shape[1]),
            'f2':'Train dictionary exact confident ID >=0.60; unseen ID uses train decoder >=0.80.',
            'history':'Newest 96 distinct valid historical item vectors; halflife 24 raw historical event depths; recent versus old at 12.',
            'ordering':'Consistent item ID tie break in neighborhoods, exact vector ties split for history winners; full calculation canonicalizes candidate IDs. Source order is never read.',
            'output':str(final),'runtime_s':round(time.monotonic()-start,2),
            'nonzero_share':{c:float(np.count_nonzero(out[:,i])/n) for i,c in enumerate(NAMES)}}
    (HERE/'geometry.json').write_text(json.dumps(report,indent=2)+'\n')
    print(final,report['runtime_s'],flush=True)

if __name__=='__main__':
    main()

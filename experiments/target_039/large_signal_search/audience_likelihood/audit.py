"""Independent reconstruction of the conditional demand and shown density features from raw input."""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from ..sequential_transducer.data import ROOT as STAGING, vectors
from ..sequential_transducer.stage import inventory

HERE=Path(__file__).resolve().parent
OUT=Path('/tmp/avito-audience-likelihood')
BANK=Path('/tmp/avito-exact-coexposure-contrast')
QUERY=Path('/tmp/avito-exact-validation-replay')
TRAJ=Path('/tmp/avito-supervised-item-identity/trajectory-choice')
TAGS=('late-same','late-diff','late-same-near','late-diff-near')
CUT=1789603200
FIELDS=['feed_id','user_id','timestamp','user_embedding','history__item_id','history__item_id__embedding_idx','item_id']
SEED=128534


def arr(root,name):return np.load(root/(name+'.npy'),mmap_mode='r')


def receipt(name,r):
    path=HERE/name;tmp=path.with_suffix('.partial.json');tmp.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def source_time():
    src,uid,tm=(arr(BANK,'source-'+k) for k in ['feed','uid','timestamp'])
    docs=arr(OUT,'docmap')
    assert np.array_equal(docs[src],np.arange(len(src))) and len(np.unique(uid))==len(uid)
    banned=np.unique(np.concatenate([arr(part,'uid') for split in ['val','test'] for part in (STAGING/split).glob('???')]))
    assert not np.isin(uid,banned[banned>0]).any()
    older=tm<CUT
    all_prior=[]
    for p in (STAGING/'train').glob('???'):
        ix=arr(p,'timestamp')<CUT; all_prior.append(arr(p,'uid')[ix])
    prior=np.unique(np.concatenate(all_prior));prior=prior[(prior>0)&~np.isin(prior,banned)]
    assert np.isin(uid[older],prior).all()
    sets={}
    for t in TAGS:
        u=arr(TRAJ/t,'uid');times=arr(TRAJ/t,'time');assert (times>CUT).all() and not np.isin(u,uid[older]).any()
        sets[t]=dict(buyers=len(np.unique(u)),min_time=int(times.min()),own_earlier_donor_count=0)
    val=np.concatenate([arr(d,'timestamp') for d in (STAGING/'val').glob('???')])
    assert tm.max()<val.min()
    r=dict(docs=len(uid),distinct_source_uids=len(np.unique(uid)),all_doc_to_feed_ids_exact=True,val_and_test_known_overlap=0,
            source_eligible_before_cut=len(prior),source_retained_before_cut=int(older.sum()),early_users_omitted_by_whole_train_latest_snapshot=int(len(prior)-older.sum()),
            source_max_time=int(tm[older].max()),cut=CUT,source_holdouts=sets,latest_train=int(tm.max()),earliest_val=int(val.min()))
    receipt('audit-time.json',r);return r


def shuffle_check(shuffle,cut,terms):
    sp=arr(BANK,'shown-ptr');sd=arr(BANK,'shown-doc');ts=arr(BANK,'source-timestamp')
    if ts.max()<cut:deg=np.diff(sp)
    else:
        cs=np.r_[0,np.cumsum(ts[sd]<cut,dtype='i8')];deg=np.diff(cs[sp])
    categories=arr(BANK,'category');active=np.unique(arr(QUERY,'query_item'));active=active[active>=0]
    # Derive the exact degree/category strata without invoking production permutation code.
    rng=np.random.default_rng(34634);order=rng.permutation(active)
    order=order[np.lexsort((deg[order],categories[order]))];p=np.full(len(terms),-1,'i4')
    for g in np.split(order,np.flatnonzero((np.diff(deg[order])!=0)|(np.diff(categories[order])!=0))+1):
        if len(g)>1:p[g]=np.roll(g,len(g)//2)
    if shuffle is not None:np.testing.assert_array_equal(p,shuffle)
    known=p>=0;assert np.all(p[known]!=np.flatnonzero(known)) and len(np.unique(p[known]))==known.sum()
    np.testing.assert_array_equal(categories[p[known]],categories[known]);np.testing.assert_array_equal(deg[p[known]],deg[known])
    return p,dict(assigned=int(known.sum()),unmatched_active=int(len(active)-known.sum()),category_disagreement=0,display_count_disagreement=0)


def raw_rows(split,which):
    # Merge by exact feed key, so query and source independently recover physical rows.
    unique=pl.Series('which',sorted(which),dtype=pl.Int32).implode()
    df=pl.scan_parquet(list(inventory(split).values())).select(FIELDS).filter(pl.col('feed_id').is_in(unique)).collect()
    assert len(df)==len(which) and df['feed_id'].n_unique()==len(df)
    return {int(row[0]):row[1:] for row in df.iter_rows()}


def normalize(v):
    v=v.astype('f4')
    return v/max(np.linalg.norm(v),np.float32(1.e-10))


def project(v,mean,projection):
    v=np.asarray(v,'f4');return (np.rint(127*normalize((normalize(v)-mean)@projection)).astype('i1') if v.any()
                                  else np.zeros(32,'i1'))


def features():
    rng=np.random.default_rng(SEED)
    ids=arr(QUERY,'terms');dp=arr(BANK,'demand-ptr');dd=arr(BANK,'demand-doc')
    sp=arr(BANK,'shown-ptr');sd=arr(BANK,'shown-doc');tm=arr(BANK,'source-timestamp')
    uid=arr(BANK,'source-uid');fid=arr(BANK,'source-feed');norm=np.load(OUT/'pca.npz')
    pp,pinfo=shuffle_check(arr(OUT,'val-shuffle'),2**31-1,ids);ps,sinfo=shuffle_check(None,CUT,ids)
    counts=[2,3,6,7,10,11];active=pl.read_parquet(QUERY/'witness.parquet',columns=['feed_id','item_id'])
    q_feed=active['feed_id'].to_numpy();q_id=active['item_id'].to_numpy();val=arr(OUT,'val')
    samples=[]
    def pick(tag,values,feeds,items,cut,p,limit):
        mappings=np.searchsorted(ids,items).clip(max=len(ids)-1)
        okay=(ids[mappings]==items)&(p[mappings]>=0);np.testing.assert_array_equal(items[okay],ids[mappings[okay]])
        safe=p[mappings].clip(min=0)
        okay&=(np.diff(dp)[mappings]<=32)&(np.diff(sp)[mappings]<=32)&(np.diff(sp)[safe]<=32)
        detailed=okay & (values[:,counts]>=2).all(1)
        eligible=np.flatnonzero(detailed);assert len(eligible)>0
        chosen=rng.choice(eligible,min(limit,len(eligible)),replace=False)
        extra=np.flatnonzero(okay&(values[:,2]>0)&(values[:,3]==0)&(values[:,6]>0))
        chosen=np.unique(np.r_[chosen,rng.choice(extra,min(5,len(extra)),replace=False)])
        for i in chosen:samples.append((tag,int(feeds[i]),int(mappings[i]),int(p[mappings[i]]),cut,values[i].copy()))
    pick('val',val,q_feed,q_id,2**31-1,pp,64)
    for tag in TAGS:
        path=OUT/(tag+'.npy')
        if path.is_file():
            rr=arr(TRAJ/tag,'roster');vals=np.load(path,mmap_mode='r')
            pick(tag,vals,np.repeat(rr[:,2:4].ravel(),2),rr[:,[0,1,1,0]].ravel(),CUT,ps,8)
    needed=set();refs={}
    for tag,feed,k,m,cut,_ in samples:
        for typ,t,a,b in [('d',k,dp,dd),('s',k,sp,sd),('s',m,sp,sd)]:
            ids_=b[a[t]:a[t+1]];ids_=ids_[tm[ids_]<cut];needed.update(ids_.tolist());refs[(typ,t,cut)]=ids_
    dfid=fid[list(needed)]
    source=raw_rows('train',set(dfid.tolist())|{x[1] for x in samples if x[0]!='val'})
    valraw=raw_rows('val',{x[1] for x in samples if x[0]=='val'})
    banks={s:vectors(s) for s in ('val','train')}
    cached_event=arr(OUT,'event-state');cached_valid=arr(OUT,'event-valid');cached_pre=arr(OUT,'donor-state');cached_users=arr(OUT,'donor-vector')
    events=0; valid_events=0;older_than_128=0;perm_rows=0;err=[];logit_err=[]
    qerrs=[];checks=set();terms_seen=set()
    @lru_cache(maxsize=65536)
    def emb(split,x):
        v=project(banks[split][x],norm['im'],norm['ia'])
        return v
    def ctx(split,rr,offset=0,focal=0):
        u,ts,ux,hh,xx,items_=rr
        hh=hh[:128];xx=xx[:128];prev=set();out=np.zeros(32,'f4')
        for j in range(offset,min(len(hh),offset+12)):
            it,idx=hh[j],xx[j]
            if focal and focal==it:return None
            if it<=0 or it in prev or idx<0:continue
            vector=emb(split,idx)
            if not vector.any():continue
            prev.add(it)
            # C++ accumulates float32 and uses lround after normalization.
            w=np.float32(1)/(np.float32(1)+np.float32(j-offset)*np.float32(.18));out+=w*vector.astype('f4')
        if len(prev)<2 or not out.any():return None
        out=127*normalize(out);return (np.sign(out)*np.floor(abs(out)+.5)).astype('i1')
    def vector(u):return project(u,norm['um'],norm['ua'])
    def push(x,y,where):
        if x is None or y is None:return
        xx=x.astype('i4');yy=y.astype('i4')
        if xx@xx>=100 and yy@yy>=100:where.append(float(np.exp(8*float(xx@yy)/(127**2))))
    def errcheck(actual,y):return int(np.max(abs(actual.astype('i2')-(np.zeros(32,'i2') if y is None else y.astype('i2')))))
    for tag,feed,k,p,cut,actual in samples:
        split='val' if tag=='val' else 'train';cur=valraw[feed] if tag=='val' else source[feed]
        assert cur[1]>int(tm.max() if tag=='val' else CUT)
        user=vector(cur[2]);h=ctx(split,cur);computed=[]
        for typ,t in [('d',k),('s',k),('s',p)]:
            target=int(ids[t]); long,short=[],[]
            for di in refs[(typ,t,cut)]:
                d=int(di);raw=source[int(fid[d])];terms_seen.add((d,target,typ))
                assert int(uid[d])==raw[0] and int(tm[d])==raw[1] and raw[0]!=cur[0] and raw[1]<cut
                ux=vector(raw[2]);err.append(errcheck(cached_users[d],ux));push(user,ux,long)
                if typ=='d':
                    hh=raw[3];assert target in hh
                    p0=hh.index(target);e=ctx('train',raw,p0+1,target); event=dp[t]+np.searchsorted(dd[dp[t]:dp[t+1]],di)
                    assert dd[event]==d and bool(cached_valid[event])==(e is not None)
                    err.append(errcheck(cached_event[event],e));events+=1;valid_events+=int(e is not None);older_than_128+=int(p0>=128)
                    push(h,e,short)
                else:
                    assert target in raw[5];x=ctx('train',raw);err.append(errcheck(cached_pre[d],x))
                    if target not in raw[3][:12]:push(h,x,short)
            for bucket in [long,short]:computed.append(np.log((4+sum(bucket))/(len(bucket)+4)))
            computed.extend([len(long),len(short)])
        real=np.asarray(computed);assert np.array_equal(actual[counts],real[counts])
        nd=abs(real-actual);qerrs.append(float(nd.max()));logit_err+=nd.tolist()
    assert max(err)<=1 and max(qerrs)<.003
    r=dict(seed=SEED,rows_by_set={s:sum(x[0]==s for x in samples) for s in ['val',*TAGS]},raw_source_feeds=len(source),raw_official_feeds=len(valraw),
        distinct_source_doc_term_pairs=len(terms_seen),donor_entries_checked=events,valid_action_pre_states=valid_events,action_beyond_first_128=older_than_128,
        max_abs_quantized_vector_difference=max(err),nonexact_stage_vectors=int((np.asarray(err)>0).sum()),
        all_sampled_six_denominators_exact=True,maximum_absolute_feature_difference=max(qerrs),mean_absolute_feature_difference=float(np.mean(logit_err)),
        official_shown_control=pinfo,source_shown_control=sinfo,actual_earlier_donor_own_uid_matches=0,raw_fields=FIELDS)
    # Isolate the reduction kernel from PCA rounding and fused float32 accumulation.
    # The raw audit above is independent of this cached-coordinate check.
    from .extract import query_context
    raw_query={}
    for split,keys in [('val',np.unique(q_feed)),('train',np.unique(np.concatenate([arr(TRAJ/t,'roster')[:,2:4].ravel() for t in TAGS])))]:
        uu,hh,_,_=query_context(split,keys)
        raw_query[split]=(keys,uu,hh)
    recent=arr(OUT,'donor-recent');raw_err=[]
    def density(q,mat):
        q=q.astype('i4'); mat=np.asarray(mat,'i4')
        keep=((mat*mat).sum(1)>=100)&(q@q>=100);mat=mat[keep]
        return np.log((4+np.exp((mat@q)*(8/127**2)).sum())/(4+len(mat))),len(mat)
    for tag,feed,k,p_,cut,actual in samples:
        split='val' if tag=='val' else 'train';keys,uu,hh=raw_query[split];qix=keys.searchsorted(feed)
        calc=[]
        for typ,t in [('d',k),('s',k),('s',p_)]:
            docs=refs[typ,t,cut]; long,n_long=density(uu[qix],cached_users[docs])
            if typ=='d':
                edges=dp[t]+np.searchsorted(dd[dp[t]:dp[t+1]],docs);edge_ok=cached_valid[edges].astype(bool)
                matrix=cached_event[edges[edge_ok]]
            else:
                matrix=cached_pre[docs[(recent[docs]!=ids[t]).all(1)]]
            short,n_short=density(hh[qix],matrix)
            calc.extend([long,short,n_long,n_short])
        np.testing.assert_array_equal(np.asarray(calc,'f4'),actual)
        raw_err.append(float(abs(np.asarray(calc)-actual).max()))
    r['conditional_density_from_quantized_inputs_bitwise_float32_match']=True
    r['conditional_density_before_float32_cast_max_error']=max(raw_err)
    receipt('audit-features.json',r);print(r,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['time','features']);a=p.parse_args()
    source_time() if a.mode=='time' else features()

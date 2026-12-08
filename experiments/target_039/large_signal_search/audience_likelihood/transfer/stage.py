"""Strictly foreign D-only/E-only audience assignments with held-out buyers and listing IDs."""
import argparse
import json
import hashlib
import os
from pathlib import Path

import numpy as np

from ..stage import BANK, QUERY, CUT, raw_dir
from ..stage import WORK as CONTEXT

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-audience-transfer')
TRAJ=Path('/tmp/avito-supervised-item-identity/trajectory-choice')
INVERSE=Path('/tmp/avito-identity-resolution/train-row-id.npy')
GOLD=np.uint64(11400714819323198485)
BUYER=np.uint64(15111065706836454659)
SEED=651915


def ar(root,name):return np.load(root/(name+'.npy'),mmap_mode='r')


def save(path,value):
    tmp=path.with_suffix('.partial.json');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def source():
    terms=ar(QUERY,'terms');docmap=ar(CONTEXT,'docmap')
    reverse=np.load(INVERSE,mmap_mode='r')
    times=ar(BANK,'source-timestamp');uid=ar(BANK,'source-uid')
    holds=np.unique(np.concatenate([ar(TRAJ/t,'uid') for t in ['late-same','late-diff','late-same-near','late-diff-near']]))
    official=np.unique(np.concatenate([ar(p,'uid') for split in ['val','test'] for p in raw_dir(split)]))
    assert not np.isin(uid,official[official>0]).any()
    allowed=(times<CUT)&(uid>0)&~np.isin(uid,holds)
    assert allowed.sum()==1777968 and not np.isin(uid[allowed],holds).any()
    lut=np.full(max(int(terms[-1])+1,112000000),-1,'i4');lut[terms]=np.arange(len(terms),dtype='i4')
    high=np.iinfo(np.int32).max
    lo=np.full(len(terms),high,'i4');hi=np.full(len(terms),-1,'i4')
    lo_c=np.full(len(terms),127,'i1');hi_c=np.zeros(len(terms),'i1')
    valid_raw=0;unstable_reverse=0
    for n,path in enumerate(raw_dir('train')):
        f=ar(path,'feed'); ix=docmap[np.minimum(f,len(docmap)-1)]
        keep=(f<len(docmap))&(ix>=0)&allowed[np.maximum(ix,0)]
        shown=np.repeat(keep,ar(path,'size'));raw=ar(path,'iid')[shown];rows=ar(path,'idx')[shown];cat=ar(path,'cat')[shown]
        cc=lut[raw];mask=cc>=0
        raw=raw[mask];rows=rows[mask];cat=cat[mask];cc=cc[mask]
        np.minimum.at(lo_c,cc,cat);np.maximum.at(hi_c,cc,cat)
        mask=rows>=0;col=cc[mask];ii=rows[mask]
        valid_raw+=len(ii);reversed_ids=reverse[ii];unstable_reverse+=int(np.count_nonzero(reversed_ids!=raw[mask]))
        # A conflict or an unresolved row is never silently treated as belonging to this listing.
        bad=reversed_ids!=raw[mask];lo[col[bad]]=-2
        np.minimum.at(lo,col,ii);np.maximum.at(hi,col,ii)
    chosen=(lo>=0)&(lo==hi)&(lo_c==hi_c)&(lo_c>0)
    coordinates=ar(CONTEXT,'train-item');index=lo.copy();index[~chosen]=-1
    tab=np.flatnonzero(chosen)
    for i in range(0,len(tab),65536):
        z=tab[i:i+65536];index[z[~np.any(coordinates[index[z]],axis=1)]]=-1
    category=lo_c.copy();category[index<0]=0
    np.save(WORK/'item-row.npy',index);np.save(WORK/'category.npy',category);np.save(WORK/'allowed.npy',allowed)
    stats=dict(early_buyers=int(allowed.sum()),excluded_late_buyers=int((holds>0).sum()),excluded_known_official=int((official>0).sum()),
      actual_early_source_late_uid_overlap=int(np.isin(uid[allowed],holds).sum()),actual_early_source_official_uid_overlap=int(np.isin(uid[allowed],official).sum()),
      source_max_timestamp=int(times[allowed].max()),stable_nonzero_item_profiles=int((index>=0).sum()),all_prior_term_appearances_having_row=valid_raw,
      inverse_raw_id_conflicting_occurrences=unstable_reverse,ambiguous_multiple_nonmissing_rows=int(((lo!=hi)&(hi>=0)).sum()),ambiguous_categories=int(((lo_c!=hi_c)&(hi_c>0)).sum()))
    save(WORK/'source.json',stats);print('SOURCE',stats,flush=True)


def pack(t,d):
    return (t.astype('u8')<<np.uint64(32))|d.astype('u8')


def contains(sorted_values,query):
    s=np.searchsorted(sorted_values,query)
    return (s<len(sorted_values))&(sorted_values[s.clip(max=len(sorted_values)-1)]==query)


def quota(cap,n,rng):
    if int(cap.sum())<=n:return cap.copy()
    q=np.zeros_like(cap)
    for t in range(1,int(cap.max())+1):
        ix=np.flatnonzero(cap>=t);remaining=n-int(q.sum())
        if len(ix)>remaining:
            ix=rng.choice(ix,remaining,replace=False)
        q[ix]+=1
        if int(q.sum())>=n:break
    return q


def termrefs(keys,positions,counts,rng):
    picks=np.asarray(rng.random(len(keys))*counts[keys],dtype='i4')
    return positions[keys]+picks


def sample():
    rng=np.random.default_rng(SEED);terms=ar(QUERY,'terms');S=len(terms);ids=ar(WORK,'item-row');cat=ar(WORK,'category')
    allowed=ar(WORK,'allowed');uid=ar(BANK,'source-uid')
    puser=(uid.astype('u8')*BUYER)>>np.uint64(61);pitem=(terms.astype('u8')*GOLD)>>np.uint64(61)
    dptr,d,spt,e=(ar(BANK,k) for k in ['demand-ptr','demand-doc','shown-ptr','shown-doc'])
    nterms=np.arange(S,dtype='i4')
    dt=np.repeat(nterms,np.diff(dptr));et=np.repeat(nterms,np.diff(spt));dk=pack(dt,d);ek=pack(et,e)
    active=ids>=0
    user=ar(CONTEXT,'donor-vector');pre=ar(CONTEXT,'donor-state')
    prior=allowed&np.any(user,axis=1)
    d0=np.flatnonzero((ar(CONTEXT,'event-valid')>0)&prior[d]&active[dt]).astype('i4')
    e0=np.flatnonzero(prior[e]&np.any(pre,axis=1)[e]&active[et]).astype('i4')
    cutd=contains(ek,dk[d0]);cute=contains(dk,ek[e0])
    d1=d0[~cutd];e1=e0[~cute]
    shown_frequency=np.bincount(et[allowed[e]],minlength=S)
    proto=dict(source=json.loads((WORK/'source.json').read_text()),seed=SEED,cut=CUT,per_item_cap=12,
             cutoff_policy='strictly older shared snapshot, positive buyer, no known official or late source buyer',
             split='uint64(raw_id)*11400714819323198485 >> 61 == 0 held for both focal and reference listing; uint64(uid)*15111065706836454659 >> 61 == 0 held for buyer',
             roles='D-only: observed historical item with valid strictly previous context and no shown posting; E-only: observed display with no historical posting. Both buyer vectors valid, E previous context valid.',
             direct_filtered_edges=[len(d1),len(e1)],intersecting_demands_shows_removed=[int(cutd.sum()),int(cute.sum())],stages={})
    coord=ar(CONTEXT,'train-item')
    for label,targ in [('train',2000000),('hold',250000)]:
        h=label=='hold'; termfold=(pitem==0)==h;userfold=(puser==0)==h
        di=d1[termfold[dt[d1]]&userfold[d[d1]]];ei=e1[termfold[et[e1]]&userfold[e[e1]]]
        rng.shuffle(di);rng.shuffle(ei)
        di=di[np.argsort(dt[di],kind='stable')];ei=ei[np.argsort(et[ei],kind='stable')]
        dn=np.bincount(dt[di],minlength=S);en=np.bincount(et[ei],minlength=S)
        da=np.r_[0,dn.cumsum(dtype='i8')[:-1]];ea=np.r_[0,en.cumsum(dtype='i8')[:-1]]
        unique_cap=np.minimum(np.minimum(dn,en),12);max_cap=np.minimum(dn*en,12)
        q=quota(unique_cap,targ,rng)
        if int(q.sum())<targ:
            # Fill the rare-side shortfall only after all one-to-one opportunities have been used.
            residual=quota(max_cap-q,targ-int(q.sum()),rng);q+=residual
        tt=np.repeat(nterms,q);start=np.r_[0,q.cumsum(dtype='i8')[:-1]]
        k=np.arange(len(tt),dtype='i8')-start[tt]
        big=np.maximum(dn[tt],en[tt]);small=np.minimum(dn[tt],en[tt])
        leader=k%big;follower=(leader+k//big)%small
        dloc=da[tt]+np.where(dn[tt]>=en[tt],leader,follower);eloc=ea[tt]+np.where(dn[tt]>=en[tt],follower,leader)
        devent=di[dloc];ddoc=d[devent];edoc=e[ei[eloc]]
        assert np.all(dt[devent]==tt) and np.all(et[ei[eloc]]==tt) and np.all(ddoc!=edoc)
        assert np.all(ar(CONTEXT,'event-valid')[devent]>0) and prior[ddoc].all() and prior[edoc].all()
        assert not contains(ek,pack(tt,ddoc)).any() and not contains(dk,pack(tt,edoc)).any()
        original_count=len(tt)
        ref=np.full(len(tt),-1,'i4');fallback=np.zeros(len(tt),bool)
        basekey=cat.astype('i4');degree_bin=np.searchsorted([3,15,63,255],shown_frequency)
        peer=active&termfold&(dn>0)&(en>0)
        for coarse in (False,True):
            group=basekey if coarse else basekey*8+degree_bin
            pool=np.flatnonzero(peer).astype('i4');pool=pool[np.argsort(group[pool],kind='stable')]
            cnt=np.bincount(group[pool],minlength=512);begin=np.r_[0,cnt.cumsum(dtype='i8')[:-1]]
            for j in range(12):
                ix=np.flatnonzero((ref<0)&(cnt[group[tt]]>1))
                if not len(ix):break
                rr=pool[termrefs(group[tt[ix]],begin,cnt,rng)]
                kd,ke=pack(rr,ddoc[ix]),pack(rr,edoc[ix])
                valid=(rr!=tt[ix])&~contains(dk,kd)&~contains(ek,kd)&~contains(dk,ke)&~contains(ek,ke)
                ref[ix[valid]]=rr[valid];fallback[ix[valid]]=coarse
        ok=ref>=0
        tt=tt[ok];ddoc=ddoc[ok];edoc=edoc[ok];devent=devent[ok];ref=ref[ok]
        assert np.all(cat[tt]==cat[ref]) and np.all(ref!=tt)
        iidx=ids[tt];ridx=ids[ref];inverse=np.load(INVERSE,mmap_mode='r')
        np.testing.assert_array_equal(inverse[iidx],terms[tt]);np.testing.assert_array_equal(inverse[ridx],terms[ref])
        ff=len(tt);rows=rng.permutation(ff);path=WORK/(label+'.npz');temp=WORK/(label+'.partial.npz')
        f,r,dv,ev,event,fi,ri=[v[rows].astype('i4') for v in (terms[tt],terms[ref],ddoc,edoc,devent,iidx,ridx)]
        np.savez(temp,item=f,refitem=r,d_doc=dv,e_doc=ev,d_event=event,iidx=fi,refidx=ri,cat=cat[tt[rows]].astype('i1'),
                 ivec=coord[fi],refvec=coord[ri]);os.replace(temp,path)
        prs=np.unique(np.stack([tt,ddoc,edoc],axis=1),axis=0);assert len(prs)==ff
        stats=dict(rows=ff,distinct_items=int(len(np.unique(tt))),available_items_both_roles=int((max_cap>0).sum()),cap12_unique_pairs=int(max_cap.sum()),
                   cap12_without_reusing_buyers_within_item=int(unique_cap.sum()),realized_distinct_item_donor_D=int(len(np.unique(pack(tt,ddoc)))),
                   realized_distinct_item_donor_E=int(len(np.unique(pack(tt,edoc)))),unique_D_and_E_triplets=len(prs),distinct_buyers=int(np.unique(np.r_[ddoc,edoc]).size),
                   assigned_without_same_bin=int(fallback[ok].sum()),discarded_without_same_category_absent_reference=int(original_count-ff),
                   unique_reference_items=int(len(np.unique(ref))),max_per_id=int(np.bincount(tt,minlength=S).max()),both_role_count=[len(di),len(ei)])
        proto['stages'][label]=stats
        print(label,stats,flush=True)
    with np.load(WORK/'train.npz') as train,np.load(WORK/'hold.npz') as held:
        for keys in [('item','refitem'),('d_doc','e_doc')]:
            assert not np.intersect1d(np.r_[train[keys[0]],train[keys[1]]],np.r_[held[keys[0]],held[keys[1]]]).size
    proto['held_focal_or_reference_item_overlap']=0;proto['held_buyer_overlap']=0
    save(HERE/'stage.json',proto)


def audit():
    from ..audit import raw_rows
    paths=[WORK/(k+'.npz') for k in ['train','hold']]
    srcf=ar(BANK,'source-feed');ut=ar(BANK,'source-uid');ts=ar(BANK,'source-timestamp')
    idvec=ar(CONTEXT,'train-item');v=ar(CONTEXT,'event-valid')
    sid=np.load(INVERSE,mmap_mode='r');out={}
    for n,pa in enumerate(paths):
        with np.load(pa) as z:
            rng=np.random.default_rng(745180+n);ix=rng.choice(len(z['item']),128,replace=False)
            a={k:z[k][ix] for k in z.files}
        d=a['d_doc'];e=a['e_doc'];wanted=set(srcf[np.r_[d,e]].tolist());rows=raw_rows('train',wanted)
        n_pos=0
        for k,(dd,ee) in enumerate(zip(d,e)):
            j,ref,ev=map(int,[a['item'][k],a['refitem'][k],a['d_event'][k]])
            dr,er=rows[int(srcf[dd])],rows[int(srcf[ee])]
            assert ut[dd]==dr[0] and ut[ee]==er[0] and dr[0]!=er[0]
            assert max(dr[1],er[1])<CUT and j in dr[3] and j not in dr[5] and j not in er[3] and j in er[5]
            assert not any(ref in r[field] for r in (dr,er) for field in (3,5))
            pos=dr[3].index(j);assert pos+2<min(len(dr[3]),128) and j not in dr[3][pos+1:min(128,pos+13)] and v[ev]
            n_pos+=pos
        np.testing.assert_array_equal(a['item'],sid[a['iidx']]);np.testing.assert_array_equal(a['refitem'],sid[a['refidx']])
        np.testing.assert_array_equal(a['ivec'],idvec[a['iidx']]);np.testing.assert_array_equal(a['refvec'],idvec[a['refidx']])
        out[pa.stem]=dict(assignments_sampled=len(d),raw_train_feeds=len(wanted),raw_role_mismatches=0,raw_reference_present_in_either_donor=0,
                          source_vector_mismatches=0,mean_action_history_position=n_pos/len(d))
    receipt=json.loads((HERE/'stage.json').read_text());receipt['raw_replay']=out
    receipt['stage_sha256']={}
    for path in paths:
        with path.open('rb') as file:receipt['stage_sha256'][path.name]=hashlib.file_digest(file,'sha256').hexdigest()
    save(HERE/'stage.json',receipt);print('raw replay',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['source','sample','audit'],default='source',nargs='?')
    WORK.mkdir(exist_ok=True);mode=p.parse_args().mode
    {'source':source,'sample':sample,'audit':audit}[mode]()

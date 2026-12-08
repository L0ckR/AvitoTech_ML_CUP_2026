"""Rebuild all paired impressions from the official 512 shards independent of intermediate eligible files."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from .data import HERE,WORK,CUT,FILES,TEST,VAL
from ..market.graph import RAW_TRAIN,embeddings


def main():
    pairs=pl.read_parquet(WORK/'pairs.parquet');ro=pl.read_parquet(WORK/'roster.parquet').sort('doc');num=len(pairs);rows=np.arange(2*num)
    seen=pl.concat([pl.scan_parquet(str(k/'*.parquet')).select('user_id','timestamp').collect() for k in (VAL,TEST)])
    source=pl.scan_parquet(FILES).select('feed_id','user_id','timestamp').filter((pl.col('user_id')>0)&~pl.col('user_id').is_in(seen['user_id'].unique().implode())).collect().sort('user_id','timestamp','feed_id').unique('user_id',keep='first',maintain_order=True).sort('feed_id')
    assert source.equals(ro.select(source.columns)); assert ro['user_id'].n_unique()==len(ro)
    doc=np.r_[pairs['positive'].to_numpy(),pairs['negative'].to_numpy()];ff=ro['feed_id'].to_numpy()[doc];u=ro['user_id'].to_numpy()[doc];ii=np.tile(pairs['item_id'].to_numpy(),2);sl=np.r_[pairs['positive_pos'],pairs['negative_pos']];tt=np.r_[pairs['positive_t'],pairs['negative_t']];label=np.repeat([1,0],num);cat=np.tile(pairs['category_id'].to_numpy(),2)
    assert np.array_equal(tt,ro['timestamp'].to_numpy()[doc]);assert np.all(u[:num]!=u[num:]) and np.all(tt[:num]//172800==tt[num:]//172800) and np.all(sl[:num]//3==sl[num:]//3)
    assert np.all(pairs['split'].to_numpy()==np.where(tt[:num]<CUT,'early','late')) and np.all((tt[:num]<CUT)==(tt[num:]<CUT))
    assert len(np.intersect1d(u[tt<CUT],u[tt>=CUT]))==0
    # Use official raw ID pairs. Every target raw row is located by original feed and listing, without eligible-cache positions or groups.
    pack=lambda f,i:f.astype('i8')*(1<<28)+i.astype('i8')
    match=pack(ff,ii);order=np.argsort(match);key=match[order]
    assert np.all(key[1:]!=key[:-1]);relevant=np.unique(ff)
    positive_ix=pairs['ix'].to_numpy();idx=np.full(len(doc),-1,'i4');count=np.zeros(len(doc),'i2');flags=np.zeros(len(doc),'u1');location=np.zeros(len(doc),'i2');view_later=np.zeros(len(doc),bool);other_later=np.zeros(len(doc),bool)
    inp=np.load(WORK/'buyers.npy',mmap_mode='r')
    rng=np.random.default_rng(219146);sample=rng.choice(rows,min(len(rows),2048),replace=False);requested=np.unique(ff[sample]);profile_checks=0
    fields=['item_id','target','pos','category_id','item_id__embedding_idx']
    for n,path in enumerate(FILES):
        df=pl.scan_parquet(path).select('feed_id',*fields).filter(pl.col('feed_id').is_in(relevant)).collect()
        f=df['feed_id'].to_numpy();ns=df['item_id'].list.len().to_numpy().astype('i8');st=np.r_[0,ns.cumsum()[:-1]];assert np.all(ns>0);feed=np.repeat(f,ns)
        i,y,p,c,x=[df[k].explode().to_numpy() for k in fields]
        raw=pack(feed,i);j=np.searchsorted(key,raw).clip(max=len(key)-1);hits=np.flatnonzero(key[j]==raw);rec=order[j[hits]]
        np.add.at(count,rec,1);np.bitwise_or.at(flags,rec,(1<<y[hits]).astype('u1'))
        m=(p[hits]==sl[rec])&(y[hits]==label[rec])&(c[hits]==cat[rec])&(x[hits]>=0);hits=hits[m];rec=rec[m];idx[rec]=x[hits];np.add.at(location,rec,1)
        last=np.maximum.reduceat(np.where(y>0,p,-1),st);highest=(p==np.repeat(last,ns))&(y>0);ref=np.maximum.reduceat(np.where(highest,i,0),st);second=np.maximum.reduceat(np.where((y>0)&(i!=np.repeat(ref,ns)),p,-1),st)
        local=np.searchsorted(st,hits,side='right')-1;view_later[rec]=last[local]>p[hits]
        other_later[rec]=np.where(i[hits]!=ref[local],last[local],second[local])>p[hits]
        req=np.intersect1d(f,requested)
        if len(req):
            v=pl.scan_parquet(path).select('feed_id','user_id','user_embedding').filter(pl.col('feed_id').is_in(req)).collect();ix=np.searchsorted(ro['feed_id'],v['feed_id']);np.testing.assert_array_equal(ro['user_id'].to_numpy()[ix],v['user_id']);np.testing.assert_array_equal(inp[ix],np.asarray(v['user_embedding'].to_list(),'i1'));profile_checks+=len(req)
        if (n+1)%128==0:print(n+1,int((location>0).sum()),flush=True)
    assert np.all(location==1) and np.array_equal(positive_ix,idx[:num]) and view_later.all()
    drift=idx[:num]!=idx[num:];tab=embeddings(RAW_TRAIN);neq=[];dot=[]
    for block in np.array_split(np.flatnonzero(drift),max(1,int(drift.sum())//8192+1)):
        if not len(block):continue
        a=tab[idx[block]].astype('f4');b=tab[idx[block+num]].astype('f4');neq.extend(np.any(a!=b,axis=1).tolist());dot.extend(((a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)).clip(1e-6)).tolist())
    # Reconstruct a raw positive/negative feature of the matched exposure itself, independently of the pair cache.
    due=tt[:num]>=CUT;which=np.flatnonzero(due);aa=[];bb=[]
    for block in np.array_split(which,16):
        def normalized(v):return v/np.linalg.norm(v,axis=1,keepdims=True).clip(1e-8)
        vp=normalized(tab[idx[block]].astype('f4'));vn=normalized(tab[idx[num+block]].astype('f4'));du=normalized(inp[doc[block]].astype('f4'))-normalized(inp[doc[num+block]].astype('f4'))
        aa.extend((vp*du).sum(1).tolist());bb.extend((normalized(vp+vn)*du).sum(1).tolist())
    accuracy=lambda z:float(np.mean((np.array(z)>0)+.5*(np.array(z)==0)))
    report=dict(raw_shards=len(FILES),independent_roster_identical=True,roster=len(ro),checked_pairs=num,checked_raw_occurrences=len(doc),distinct_verified_user_embeddings=profile_checks,earliest_official_timestamp=int(seen['timestamp'].min()),last_training_timestamp=int(tt.max()),known_evaluation_user_overlap=0,source_train_held_buyer_overlap=0,positive_negative_same_buyer=int(np.sum(u[:num]==u[num:])),nonunique_selected_raw_exposures=int(np.sum(location!=1)),reused_feed_listing_in_pairs=0,seen_at_multiple_source_positions=int(np.sum(count>1)),exposures_with_both_labels_in_slate=int(np.sum(flags==3)),negative_exposure_with_positive_elsewhere_in_same_slate=int(np.sum(flags[num:]==3)),later_positive_missing=int(np.sum(~view_later)),later_positive_only_same_exact_listing=int(np.sum(~other_later)),matching_category_and_logged_position_rows=int(np.sum(location==1)),max_pair_slot_gap=int(np.max(abs(sl[:num]-sl[num:]))),max_pair_time_gap_seconds=int(np.max(abs(tt[:num]-tt[num:]))),different_positive_negative_vector_index_pairs=int(drift.sum()),different_positive_negative_vector_value_pairs=int(sum(neq)),vector_cosine_if_distinct_index=float(np.mean(dot)) if dot else None,held_cosine_with_positive_vector=accuracy(aa),held_cosine_with_symmetric_vector=accuracy(bb))
    (HERE/'audit-raw.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)
if __name__=='__main__':main()

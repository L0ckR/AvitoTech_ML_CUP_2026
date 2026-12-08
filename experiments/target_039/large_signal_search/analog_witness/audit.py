"""Independent raw reconstruction of analog and temporal arrival witnesses and both attached control arms."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from ..exact_covisits.data import FILES,VFILES
from ..market.graph import embeddings,RAW_TRAIN,RAW_VAL
from ..choice_expert.evaluate import FIT_END,TUNE_END

HERE=Path(__file__).resolve().parent;A=Path('/tmp/avito-analog-witness');B=Path('/tmp/avito-arrival-context')
H=['history__item_id','history__item_id__embedding_idx','history__category_id']
C=['item_id','item_id__embedding_idx','category_id']
BANKS=['recent','lag']

def unique_events(row,filtered=False):
    kept=[];seen=set()
    for i,x,c in zip(*(row[k] for k in H)):
        if i<=0 or i in seen or (filtered and (x<0 or not 0<=c<54)):continue
        seen.add(i);kept.append((i,x,c))
    return kept

def rm_sampled(index,cand):
    if not index:return []
    idx=sorted(index);n=len(idx);m=min(n,24);frac=((int(cand)*2654435761)%2**32%1009)/1009.
    return [idx[int((j+frac)*n/m)] for j in range(m)]

def mat(root,bank,m):
    return np.memmap(root/(bank+'-val')/'scores.bin',dtype='f4',mode='r').reshape((-1,2,8) if m==8 else (-1,26))

def main():
    rng=np.random.default_rng(919441)
    feeds=pl.scan_parquet(VFILES).select('feed_id','user_id','timestamp',pl.col('item_id').list.len().alias('n')).collect().sort('feed_id')
    start=np.r_[0,feeds['n'].to_numpy().astype('i8').cumsum()];asrc={bank:mat(A,bank,8) for bank in BANKS};bsrc={bank:mat(B,bank,26) for bank in BANKS}
    one=asrc['recent'];two=bsrc['recent'];ts=feeds['timestamp'].to_numpy();candidate_keys=pl.read_parquet('/tmp/avito-exact-validation-replay/witness.parquet',columns=['item_id'])['item_id'].to_numpy()
    rich=np.maximum.reduceat((one[:,0,4]>0)&(two[:,2]>0),start[:-1])
    ids=[]
    for wave in [(ts>FIT_END)&(ts<=TUNE_END),ts>TUNE_END]:
        for group,count in [(wave&rich,4),(wave&~rich,2)]:
            z=np.flatnonzero(group);ids.extend(rng.choice(z,count,replace=False).tolist())
    fk=feeds['feed_id'].to_numpy()[ids];raw=pl.scan_parquet(VFILES).select('feed_id','user_id',*H,*C).filter(pl.col('feed_id').is_in(fk)).collect()
    queries={};terms=set()
    for row in raw.iter_rows(named=True):
        q=ids[np.flatnonzero(fk==row['feed_id'])[0]];hx=unique_events(row);cc=sorted(zip(*(row[k] for k in C)))
        assert list(candidate_keys[start[q]:start[q+1]])==[r[0] for r in cc]
        ca=np.arange(start[q],start[q+1]);aa=one[ca,0];bb=two[ca]
        samples=set()
        for pick in [aa[:,4]>0,aa[:,3]>0,bb[:,2]>0,bb[:,12]>0,bb[:,7]!=bb[:,12],(aa[:,3]==0)&(bb[:,2]==0),bb[:,0]>=12]:
            pool=np.flatnonzero(pick)
            if len(pool):samples.update(rng.choice(pool,min(3,len(pool)),replace=False).tolist())
        chosen=sorted(samples);queries[q]=dict(feed=row['feed_id'],uid=row['user_id'],h=hx,c=cc,p=chosen)
        terms.update(r[0] for r in hx);terms.update(cc[j][0] for j in chosen)
    termset=np.array(sorted(terms),'i4');bankro={v:pl.read_parquet(A/v/'roster.parquet') for v in BANKS};ro={v:bankro[v]['feed_id'].to_numpy() for v in BANKS}
    terms_for={v:{i:[] for i in terms} for v in BANKS};all_keys=np.unique(np.concatenate(list(ro.values())))
    # Rebuild posting lists for the actual raw IDs, across all 512 train shards in both date ranges.
    for n,path in enumerate(FILES):
        cand=(pl.scan_parquet(path).select('feed_id',H[0]).filter(pl.col(H[0]).list.eval(pl.element().is_in(termset)).list.any())
              .with_columns(pl.col(H[0]).list.eval(pl.element().filter(pl.element().is_in(termset))).list.unique().alias('found')).select('feed_id','found').collect())
        keys=cand['feed_id'].to_numpy()
        for bank in BANKS:
            ix=np.searchsorted(ro[bank],keys).clip(max=len(ro[bank])-1);ok=ro[bank][ix]==keys
            for doc,found in zip(ix[ok],cand.filter(pl.Series(ok))['found'].to_list()):
                for it in found:terms_for[bank][it].append(int(doc))
        if (n+1)%128==0:print('rebuilt raw posting shards',n+1,flush=True)
    fetch=set();stats={};docs={};maps={};records={}
    for bank in BANKS:
        docs[bank]=np.memmap(A/bank/'docs.bin',dtype='i4',mode='r').reshape(-1,3);maps[bank]=np.memmap(A/bank/'match.bin',dtype='i4',mode='r').reshape(-1,4)
        logs=np.memmap(A/(bank+'-val')/'neighbors.bin',dtype='i4',mode='r').reshape(-1,32,4)
        records[bank]={}
        for q,v in queries.items():
            view=v['h'];hit={};uid=v['uid']
            for age,(it,_,_) in enumerate(view):
                pool=terms_for[bank][it];weight=np.float32(1/np.sqrt(np.float32(1+len(pool))))/np.sqrt(np.float32(1+age/48))
                for doc in pool:
                    if docs[bank][doc,1]==0 or docs[bank][doc,2]==uid:continue
                    score=hit.setdefault(doc,[0,np.float32(0.)]);score[0]+=1;score[1]+=weight
            ordered=sorted(hit,key=lambda d:(-hit[d][0],-hit[d][1],d))[:32];used=set();expected=[]
            mapping=maps[bank]
            for doc in ordered:
                inverse=int(mapping[doc,1]);alt=None
                for distance in range(1,129):
                    for ss in [1,-1]:
                        j=inverse+distance*ss
                        if j<0 or j>=len(mapping):continue
                        d=int(mapping[j,0])
                        if d not in hit and d not in used and docs[bank][d,2]!=uid and docs[bank][d,1] and np.array_equal(mapping[d,2:],mapping[doc,2:]):alt=d;break
                    if alt is not None:break
                if alt is None:expected.append((q,-1,-1,0));continue
                used.add(alt);expected.append((q,doc,alt,hit[doc][0]));fetch.update(ro[bank][[doc,alt]].tolist())
            expected.extend([(q,-1,-1,0)]*(32-len(expected)));np.testing.assert_array_equal(np.array(expected),logs[q]);records[bank][q]=expected
            for j in v['p']:
                index=rm_sampled(terms_for[bank][v['c'][j][0]],v['c'][j][0]);fetch.update(ro[bank][index].tolist())
        stats[bank]=dict(queries=len(queries),selected_donor_control_pairs=0,analog_rows=0,arrival_rows=0,arrival_source_visits=0,raw_self_rejections=0,excluded_query_ids_in_analog_histories=0,forbidden_ids_removed_while_building_arrival_windows=0,paired_arrival_opportunities=0,all_threshold_hits_recovered=[0,0],arrival_before_far_hits=[0,0],unmatched_before_sentinel=0,unmatched_far_sentinel=0,max_analog_error=0.,max_arrival_error=0.)
        known=feeds['user_id'].filter(feeds['user_id']>0).unique()
        overlap=int(bankro[bank]['user_id'].is_in(known.implode()).sum())
        assert overlap==0 and bankro[bank]['timestamp'].max()<feeds['timestamp'].min()
        stats[bank]['all_validation_user_overlap']=overlap
        stats[bank]['seconds_from_latest_donor_to_earliest_validation']=int(feeds['timestamp'].min()-bankro[bank]['timestamp'].max())
    raw_docs=pl.scan_parquet(FILES).select('feed_id','user_id','timestamp',*H).filter(pl.col('feed_id').is_in(np.array(list(fetch),'i4'))).collect()
    source={r['feed_id']:(r['user_id'],r['timestamp'],unique_events(r),unique_events(r,True)) for r in raw_docs.iter_rows(named=True)}
    assert len(source)==len(fetch)
    train=embeddings(RAW_TRAIN);val=embeddings(RAW_VAL)
    def unit(v):
        v=v.astype('f4');return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-8)
    for bank in BANKS:
        out=stats[bank]; aa=asrc[bank];bb=bsrc[bank]
        for q,v in queries.items():
            us=v['uid'];hist=v['h'];c=v['c'];sel=v['p'];block=set([e[0] for e in hist]+[e[0] for e in c])
            pred=np.zeros((len(sel),2,8),'f4')
            probe=hist[:24];history={g:unit(val[[x for _,x,k in probe if k==g and x>=0]]) for g in set(z[2] for z in probe) if g>=0 and any(x>=0 and k==g for _,x,k in probe)}
            history={g:vec[np.any(vec,axis=1)] for g,vec in history.items()}
            for _,dr,dc,ncommon in records[bank][q]:
                if dr<0:continue
                out['selected_donor_control_pairs']+=1
                for arm,doc in enumerate([dr,dc]):
                    uid,time,allhist,items=source[int(ro[bank][doc])];assert uid!=us and time<ts[q]
                    common=set(e[0] for e in allhist)&set(e[0] for e in hist);assert len(common)==(ncommon if arm==0 else 0)
                    cats=[g for _,x,g in items];cnt=np.bincount(cats,minlength=54);order=np.argsort(-cnt,kind='stable')
                    assert len(items)==docs[bank][doc,1] and order[0]==maps[bank][doc,2] and (order[1] if cnt[order[1]] else -1)==maps[bank][doc,3]
                    out['excluded_query_ids_in_analog_histories']+=sum(it in block for it,_,_ in items)
                    for n,j in enumerate(sel):
                        cid,idx,cat=c[j]
                        if idx<0 or not np.any(val[idx]):continue
                        keep=[(ix,g) for it,ix,g in items if it not in block and g==cat and np.any(train[ix])]
                        if not keep:continue
                        mx=np.max(unit(train[[x for x,_ in keep]])@unit(val[idx]))
                        dst=pred[n,arm];dst[0]+=1;dst[1]+=len(keep);dst[2]=max(dst[2],mx);dst[3]+=mx>=.95;dst[4]+=mx>=.985;dst[5]+=max(0,mx-.95);dst[6]+=mx>=.90;dst[7]+=mx>=.95 and ncommon>=2
            target=aa[start[q]+np.array(sel)];np.testing.assert_array_equal(pred[:,:,[0,1,3,4,6,7]],target[:,:,[0,1,3,4,6,7]])
            err=float(abs(pred-target).max());out['max_analog_error']=max(out['max_analog_error'],err);assert err<1e-4
            out['analog_rows']+=len(sel);out['all_threshold_hits_recovered']=(np.asarray(out['all_threshold_hits_recovered'])+pred[:,0,3:5].sum(0).astype(int)).tolist()
            for j in sel:
                cid=c[j][0];ds=rm_sampled(terms_for[bank][cid],cid);res=np.zeros(26,'f4')
                def push(code,x):
                    if x< -1.5:return
                    at=1+5*code;res[at:at+5]+=[1,int(x>=.95),int(x>=.90),int(x>=.985),x]
                for doc in ds:
                    uid,time,items,_=source[int(ro[bank][doc])];assert time<ts[q]
                    if uid==us:out['raw_self_rejections']+=1;continue
                    first=next(k for k,x in enumerate(items) if x[0]==cid);res[0]+=1
                    def calc(events):
                        out['forbidden_ids_removed_while_building_arrival_windows']+=sum(it in block for it,x,g in events)
                        values=[]
                        for it,x,g in events:
                            if it in block or x<0:continue
                            vv=history.get(g)
                            if vv is None or not len(vv) or not np.any(train[x]):values.append(-2.)
                            else:values.append(float((vv@unit(train[x])).max()))
                        return values
                    before=calc(items[first+1:])[:32];after=calc(items[:first][::-1])[:16];peak=lambda z:max(z,default=-2.);push(0,peak(before[:16]))
                    num=min(16,max(0,len(before)-16))
                    if num:
                        near,far=peak(before[:num]),peak(before[16:16+num]);out['unmatched_before_sentinel']+=near< -1.5;out['unmatched_far_sentinel']+=far< -1.5
                        push(1,max(-1,near));push(2,max(-1,far))
                    num=min(len(before),len(after))
                    if num:push(3,max(-1,peak(before[:num])));push(4,max(-1,peak(after[:num])))
                observed=bb[start[q]+j];counts=[n for n in range(26) if n==0 or (n-1)%5<4];np.testing.assert_array_equal(res[counts],observed[counts])
                err=float(abs(res-observed).max());out['max_arrival_error']=max(out['max_arrival_error'],err);assert err<2e-4
                out['paired_arrival_opportunities']+=int(res[6]);out['arrival_rows']+=1;out['arrival_source_visits']+=int(res[0]);out['arrival_before_far_hits']=(np.asarray(out['arrival_before_far_hits'])+res[[7,12]].astype(int)).tolist()
    out=dict(raw_shards=len(FILES),raw_query_feeds=len(queries),raw_donor_feeds=len(source),selection='4 feeds from each wave with both a strict analog and an arrival hit on a candidate + 2 others; stratified candidate sampling',banks=stats)
    (HERE/'audit.json').write_text(json.dumps(out,indent=2)+'\n');print(out,flush=True)
if __name__=='__main__':main()

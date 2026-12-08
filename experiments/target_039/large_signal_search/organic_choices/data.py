"""Reciprocal choices between real organic actions, with strictly older item histories."""
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import polars as pl

from ..market.graph import ROSTER,RAW_TRAIN,RAW_VAL,embeddings
from ..equality_groups.choice.fields import dictionary,lookup
from ..choice_expert.data import write

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-organic-hard-choice')
GROUP_FILE=Path('/tmp/avito-f2-entity/refined.npz')
SEED=961214
CUT=1789689600
CONTEXT=16
BANDS=8
H=['history__item_id','history__item_id__embedding_idx','history__category_id','history__event_type','history__event_source']
NBIT=4096
BLOCK=16
MIN_COS=.10
MAX_COS=.965


def hashes(item):
    x=item.astype(np.uint64)
    for seed in (12837,194371):
        z=x+np.uint64(seed)
        z=(z^(z>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
        z=(z^(z>>np.uint64(27)))*np.uint64(0x94d049bb133111eb)
        yield ((z^(z>>np.uint64(31)))&np.uint64(NBIT-1)).astype(np.int32)


def add_history(bitmap,user_index,item):
    for hi in hashes(item):
        np.bitwise_or.at(bitmap,(user_index,hi//64),np.left_shift(np.uint64(1),(hi%64).astype(np.uint64)))


def maybe_present(bitmap,row,item):
    result=np.ones(item.shape,bool)
    for hi in hashes(item):
        result&=((bitmap[row,hi//64]>>(hi%64).astype(np.uint64))&np.uint64(1))>0
    return result


def snapshots(paths):
    val=pl.read_parquet(str(RAW_VAL/'impressions/*.parquet'),columns=['user_id','timestamp'])
    official=val.filter(pl.col('user_id')>0)['user_id'].unique()
    raw=pl.scan_parquet(paths).select('feed_id','user_id','timestamp').collect()
    assert raw['timestamp'].max()<val['timestamp'].min()
    eligible=raw.filter((pl.col('user_id')>0)&~pl.col('user_id').is_in(official.implode()))
    early=(eligible.sort('user_id','timestamp','feed_id').unique('user_id',keep='first',maintain_order=True)
           .sort('feed_id').with_row_index('buyer_idx'))
    assert early['user_id'].n_unique()==len(early) and early['feed_id'].n_unique()==len(early)
    return early,{'source_shards':len(paths),'source_snapshots':len(raw),'source_known_eligible_snapshots':len(eligible),
                  'unique_earliest_known_snapshots':len(early),'uid_zero_snapshots_excluded':int((raw['user_id']==0).sum()),
                  'snapshots_from_official_val_buyers_excluded':len(raw)-int((raw['user_id']==0).sum())-len(eligible)}


def examples(paths,snap,group):
    valids=snap['feed_id']; bitmap=np.zeros((len(snap),NBIT//64),np.uint64)
    parts=[]; audit={'source_distinct_events':0,'source_positive_item_occurrences':0,'unique_original_targets_before_matching':0}
    for j,path in enumerate(paths):
        d=(pl.scan_parquet(path).filter(pl.col('feed_id').is_in(valids.implode())).select('feed_id',*H)
           .collect().join(snap,on='feed_id').sort('feed_id'))
        hs=(d.select('feed_id',*H).explode(H).filter(pl.col(H[0])>0)
            .with_columns(pl.len().over('feed_id',H[0]).alias('repeats'))
            .unique(['feed_id',H[0]],maintain_order=True,keep='first'))
        row=np.searchsorted(d['feed_id'].to_numpy(),hs['feed_id'].to_numpy())
        add_history(bitmap,d['buyer_idx'].to_numpy()[row],hs[H[0]].to_numpy())
        audit['source_distinct_events']+=len(hs);audit['source_positive_item_occurrences']+=int(hs['repeats'].sum())
        hs=(hs.group_by('feed_id',maintain_order=True).head(BANDS*4+CONTEXT)
            .with_columns((pl.col('feed_id').cum_count().over('feed_id')-1).alias('depth')))
        row=np.searchsorted(d['feed_id'].to_numpy(),hs['feed_id'].to_numpy()); col=hs['depth'].to_numpy()
        shape=(len(d),BANDS*4+CONTEXT)
        mats={}
        for name in [*H,'repeats']:
            a=np.full(shape,-1,dtype=np.int32 if name in [H[0],H[1],'repeats'] else np.int8)
            a[row,col]=hs[name].to_numpy()
            mats[name]=a
        it=mats[H[0]]; emb=mats[H[1]]
        ent=lookup(group,it)
        n=(it>0).sum(1)
        dep=np.arange(BANDS*4)
        valid=(it[:,:32]>0)&(emb[:,:32]>=0)&(ent[:,:32]>0)&(mats['repeats'][:,:32]==1)&((n[:,None]-dep)>=4)
        # Avoid reusing a target representation via another listing in its older encoded context.
        for off in range(1,CONTEXT+1):
            valid &= emb[:,:32]!=emb[:,off:off+32]
        bybin=valid.reshape(len(d),BANDS,4)
        ok=bybin.any(2)
        x,w=np.nonzero(ok)
        tgt=(w*4+bybin.argmax(2)[x,w]).astype(np.int16)
        past=tgt[:,None]+np.arange(1,CONTEXT+1)
        examples={'context_idx':emb[x[:,None],past],'context_cat':mats[H[2]][x[:,None],past],
                  'context_type':mats[H[3]][x[:,None],past],'context_source':mats[H[4]][x[:,None],past],
                  'item_idx':emb[x,tgt],'item':it[x,tgt],'uid':d['user_id'].to_numpy()[x],
                  'cat':mats[H[2]][x,tgt],'group':ent[x,tgt],'ts':d['timestamp'].to_numpy()[x],
                  'depth':tgt,'buyer_idx':d['buyer_idx'].to_numpy()[x].astype(np.int32),
                  'etype':mats[H[3]][x,tgt],'event_source':mats[H[4]][x,tgt]}
        assert ((examples['context_cat']>=0).sum(1)>=3).all()
        parts.append(examples)
        if (j+1)%32==0: print('Staged production histories',j+1,'of',len(paths),flush=True)
    merged={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    audit['unique_original_targets_before_matching']=len(merged['item'])
    return merged,bitmap,audit


def normalized(table,idx):
    out=np.empty((len(idx),table.shape[1]),np.float16)
    lengths=np.empty(len(idx),np.float32)
    for a in range(0,len(idx),30000):
        s=slice(a,a+30000);x=table[idx[s]].astype(np.float32)
        n=np.linalg.norm(x,axis=1)
        out[s]=x/np.maximum(n[:,None],1e-6);lengths[s]=n
    return out,lengths


def matched(z,bitmap,emb):
    rg=np.random.default_rng(SEED)
    vec,lens=normalized(emb,z['item_idx'])
    available=lens>0
    held=z['ts']>=CUT
    all_a=[];all_b=[];all_cos=[]; random_cos=[]
    quality={}
    for passname,fields in [('same_type_same_source',['etype','event_source']),('same_type',['etype']),('same_entity',[])]:
        pool=np.flatnonzero(available);key=z['group'][pool].astype(np.int64)
        for attr in ['cat',*fields]:key=key*128+z[attr][pool].astype(np.int64)
        key=key*2+held[pool]
        order=np.lexsort((rg.random(len(pool)),key));pool=pool[order]; key=key[order]
        breaks=np.r_[0,1+np.flatnonzero(np.diff(key)),len(key)]
        blocks=[]
        for a,b in zip(breaks[:-1],breaks[1:]):
            if b-a<2:continue
            stream=pool[a:b]
            for t in range(0,len(stream)-1,BLOCK):
                block=stream[t:t+BLOCK]
                if len(block)>=2:blocks.append(block)
        pa=[];pb=[];pc=[]
        # Random candidate sets of at most eight reciprocal alternatives. Greedy disjoint edges favour close alternatives.
        for a in range(0,len(blocks),512):
            sub=blocks[a:a+512]
            bs=np.zeros((len(sub),BLOCK),np.int32);size=np.array([len(v) for v in sub])
            for q,x in enumerate(sub): bs[q,:len(x)]=x
            half=(size+1)//2; left=bs[:,:BLOCK//2];q=np.arange(len(sub))[:,None]
            right=bs[q,(half[:,None]+np.arange(BLOCK//2)).clip(max=BLOCK-1)]
            L=left[:,:,None];R=right[:,None,:]
            sim=vec[left].astype(np.float32)@vec[right].astype(np.float32).transpose(0,2,1)
            valid=(np.arange(BLOCK//2)[None,:,None]<half[:,None,None])&(np.arange(BLOCK//2)[None,None,:]<(size-half)[:,None,None])
            valid&=(z['uid'][L]!=z['uid'][R])&(z['item'][L]!=z['item'][R])&(z['item_idx'][L]!=z['item_idx'][R])
            shape=sim.shape
            lfull=np.broadcast_to(L,shape);rfull=np.broadcast_to(R,shape)
            ix=np.nonzero(valid)
            li=lfull[ix];ri=rfull[ix]
            excluded=(maybe_present(bitmap,z['buyer_idx'][li],z['item'][ri])|maybe_present(bitmap,z['buyer_idx'][ri],z['item'][li])
                      |(z['context_idx'][li]==z['item_idx'][ri,None]).any(1)|(z['context_idx'][ri]==z['item_idx'][li,None]).any(1))
            valid[ix]=~excluded
            # Supply the random-comparison diagnostic from the same available alternatives before the semantic gate.
            random_cos.append(sim[valid][::31])
            valid&=(sim>=MIN_COS)&(sim<=MAX_COS)
            order=np.argsort(-np.where(valid,sim+rg.random(shape)*.015,-100).reshape(len(sub),-1),axis=1)
            for j,v in enumerate(sub):
                taken_l=0;taken_r=0
                for p in order[j]:
                    u,vv=divmod(int(p),BLOCK//2)
                    if not valid[j,u,vv]:break
                    if (taken_l>>u)&1 or (taken_r>>vv)&1:continue
                    taken_l|=1<<u;taken_r|=1<<vv
                    pa.append(left[j,u]);pb.append(right[j,vv]);pc.append(sim[j,u,vv])
        pa=np.array(pa,np.int32);pb=np.array(pb,np.int32);pc=np.array(pc,np.float32)
        available[pa]=False;available[pb]=False
        all_a.append(pa);all_b.append(pb);all_cos.append(pc)
        quality[passname]={'pairs':len(pa),'median_choice_cosine':float(np.median(pc)) if len(pc) else None}
        print('Matched',passname,quality[passname],flush=True)
    a=np.concatenate(all_a);b=np.concatenate(all_b);cs=np.concatenate(all_cos)
    assert len(np.unique(np.r_[a,b]))==2*len(a)
    assert np.all(z['group'][a]==z['group'][b]) and np.all(z['cat'][a]==z['cat'][b])
    assert (z['uid'][a]!=z['uid'][b]).all() and (held[a]==held[b]).all()
    assert ((cs>=MIN_COS)&(cs<=MAX_COS)).all()
    # Compress to actually used contexts and keep an auditable separation of the two row/date populations.
    used=np.sort(np.r_[a,b]); pheld=held[a]
    out={k:z[k][used] for k in ['context_idx','context_cat','context_type','context_source','item_idx','item','uid','cat','group','ts']}
    out['a']=np.searchsorted(used,a).astype(np.int32);out['b']=np.searchsorted(used,b).astype(np.int32);out['held']=pheld
    report={'matched_passes':quality,'pairs':len(a),'zero_vector_targets_excluded':int((lens==0).sum()),
            'paired_target_actions':len(used),'users_represented':int(len(np.unique(out['uid']))),
            'train_pairs':int((~pheld).sum()),'held_pairs':int(pheld.sum()),
            'train_users':int(len(np.unique(z['uid'][used][~held[used]]))),'held_users':int(len(np.unique(z['uid'][used][held[used]]))),
            'target_depth_quantiles':np.quantile(z['depth'][used],[0,.25,.5,.75,1]).tolist(),
            'cosines_quantiles':np.quantile(cs,[.05,.25,.5,.75,.95]).tolist(),
            'unselected_available_median_cosine':float(np.median(np.concatenate(random_cos))),
            'same_target_type':float((z['etype'][a]==z['etype'][b]).mean()),'same_target_source':float((z['event_source'][a]==z['event_source'][b]).mean()),
            'min_context_distinct_events':int((out['context_cat']>=0).sum(1).min()),'context_vectors_missing':int(((out['context_cat']>=0)&(out['context_idx']<0)).sum())}
    assert np.intersect1d(out['uid'][out['ts']<CUT],out['uid'][out['ts']>=CUT]).size==0
    assert out['uid'].min()>0
    return out,report,used


def main():
    WORK.mkdir(exist_ok=True)
    paths=sorted(json.loads(ROSTER.read_text()).values(),key=lambda p:Path(p).name)
    assert len(paths)==128
    snap,report=snapshots(paths); group,_=dictionary(GROUP_FILE)
    z,bitmap,st=examples(paths,snap,group);report.update(st)
    print('Eligible organic targets',len(z['item']),flush=True)
    out,stats,used=matched(z,bitmap,embeddings(RAW_TRAIN));report.update(stats)
    report.update({'seed':SEED,'cut_time_of_snapshot_utc':datetime.fromtimestamp(CUT,timezone.utc).isoformat(),
        'train_max_snapshot':int(out['ts'][out['ts']<CUT].max()),'held_min_snapshot':int(out['ts'][out['ts']>=CUT].min()),
        'timestamps':'Only the enclosing snapshot is dated. Action order is provided; individual action timestamps and elapsed times are not.',
        'published_buyer_embedding_used':False,'known_validation_user_overlap':0,'cross_partition_buyer_overlap':0,
        'context_rule':'First eligible singleton item from each of 8 nonoverlapping four-event bands in deduplicated history; next 3–16 older distinct items only.',
        'negative_rule':'Different buyers and target items in each pair; both target IDs rejected against the entire other buyer history by a no-false-negative Bloom filter. Neither target vector index appears in either submitted context.',
        'item_table':str(GROUP_FILE),'candidate_vector_source':str(RAW_TRAIN),'file':str(WORK/'train.npz')})
    write(WORK/'train.npz',out)
    # Metadata for a separate raw-source audit of a small sample.
    rng=np.random.default_rng(641023)
    selected=rng.choice(len(out['a']),min(300,len(out['a'])),replace=False)
    samples=np.r_[out['a'][selected],out['b'][selected]]
    np.savez(WORK/'audit_sample.npz',rows=samples,feed=snap['feed_id'].to_numpy()[z['buyer_idx'][used[samples]]],
             depth=z['depth'][used[samples]],pair=selected)
    (HERE/'data_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__': main()

"""Native full-slate production r02 and an unavailable-future-state diagnostic on a frozen sample."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from .data import WORK,HERE,INVENTORY,digest
from ..bracketed_choices.native import PRIOR,PRIOR_SHARDS,prior_for,read_block
from ..market.graph import RAW_TRAIN,embeddings
from ..choice_expert.evaluate import components,calibration,ranked_metrics,official_scorer
from features import candidate_features

CACHE=WORK/'native-oracle'
SEED=326119
ARMS=('tangent','shuffle','clock','oldcos')


def freeze():
    CACHE.mkdir(exist_ok=True)
    with np.load(WORK/'train.npz') as z:
        feed=z['feed'];eligible=z['state_valid'];held=z['held']
    value=feed.astype('u8')^np.uint64(SEED)
    value=(value^(value>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
    value=(value^(value>>np.uint64(27)))*np.uint64(0x94d049bb133111eb)
    value^=value>>np.uint64(31)
    selected=[]
    for flag,count in [(False,4000),(True,3500)]:
        ids=np.flatnonzero((held==flag)&eligible);selected.append(ids[np.argsort(value[ids],kind='stable')[:count]])
    index=np.sort(np.concatenate(selected))
    assert len(index)==len(np.unique(feed[index]))==7500
    return index,feed[index]


def stage():
    index,ids=freeze()
    paths={int(name.split('-')[1]):Path(p) for name,p in json.loads(INVENTORY.read_text()).items()}
    test=pl.Series(ids).implode()
    foot=pl.scan_parquet(WORK/'anchors.parquet').filter(pl.col('feed_id').is_in(test)).collect()
    numeric=np.zeros(len(foot),'i2')-1
    start=time.monotonic();book=embeddings(RAW_TRAIN)
    for shard in PRIOR_SHARDS:
        shard_ids=pl.read_parquet(paths[shard],columns=['feed_id'])['feed_id'].to_numpy()
        numeric[np.isin(foot['feed_id'].to_numpy(),shard_ids)]=shard
    manifest=[]
    for fold in [-1,*PRIOR_SHARDS]:
        chunk=foot.filter(pl.Series(numeric==fold)).sort('feed_id')
        for a in range(0,len(chunk),950):
            raw=chunk.slice(a,950)
            path=CACHE/f'raw-{fold}-{a}.parquet';raw.drop('target').write_parquet(path,compression='lz4')
            feat=candidate_features(path,book)
            # No outcome column is available to either feature preparation or the network.
            assert 'target' not in feat.columns
            tab=CACHE/f'features-{fold}-{a}.parquet';feat.write_parquet(tab,compression='lz4')
            manifest.append({'fold':fold,'raw':str(path),'features':str(tab)})
    (CACHE/'manifest.json').write_text(json.dumps(manifest))
    print('staged',len(index),'feeds, seconds',round(time.monotonic()-start,2),flush=True)


def score(device):
    import torch
    from neural_data import collate_feeds
    from experiments.target_039.position_permutation.refit.train import load_state,model_from,set_libraries
    set_libraries(device)
    if device=='cuda':
        free,total=torch.cuda.mem_get_info()
        if free<1200*1024**2:raise RuntimeError(f'Only {free/1024**2:.0f} MiB GPU memory available')
        print('free GPU MiB',round(free/1024**2),flush=True)
    state=load_state(42);model=model_from(state,device).eval()
    ordinary=pl.read_parquet(PRIOR)
    paths={int(name.split('-')[1]):Path(p) for name,p in json.loads(INVENTORY.read_text()).items()}
    pieces=[]
    while not (CACHE/'manifest.json').is_file():time.sleep(1)
    for record in json.loads((CACHE/'manifest.json').read_text()):
        fold=record['fold']
        prior=prior_for(None if fold<0 else fold,paths,ordinary,cache=False)
        data=read_block(Path(record['raw']),pl.read_parquet(record['features']),prior,state)
        n=np.diff(data.offsets);h=np.diff(data.history_offsets);order=np.lexsort((n,h//32));values=np.full(len(data.keys),np.nan,'f4')
        with torch.inference_mode():
            for a in range(0,len(data),14):
                rows=order[a:a+14];batch=collate_feeds([data[int(i)] for i in rows])
                inp={k:v.to(device) for k,v in batch.items() if k not in ('position','target')}
                score=model(inp).float().cpu().numpy()
                for j,i in enumerate(rows):values[data.offsets[i]:data.offsets[i+1]]=score[j,:n[i]]
        assert np.isfinite(values).all()
        pieces.append(data.keys.with_columns(pl.Series('native',values)))
    frame=pl.concat(pieces)
    assert frame['feed_id'].n_unique()==7500 and not frame.select('feed_id','item_id').is_duplicated().any()
    tmp=CACHE/'scores.partial';frame.write_parquet(tmp,compression='zstd');tmp.replace(CACHE/'scores.parquet')
    print('native scores',len(frame),flush=True)


def units(x):
    z=np.asarray(x,dtype='f8')
    return z/np.linalg.norm(z,axis=-1,keepdims=True).clip(1e-15)


def controls(u,tan,ts,hours,fit):
    """Time-matched source controls with no use of current slate outcomes."""
    h=np.digitize(hours,[1,6,24]); day6=ts.astype('i8')//21600
    clockhour=day6%4; cell=clockhour*4+h
    norms=np.linalg.norm(tan,axis=1); active=norms>0
    sky=np.zeros_like(tan)
    for k in np.unique(cell):
        ids=(cell==k); ref=ids&fit&active
        values=tan[ref].sum(axis=0);count=ref.sum()
        if count<2:continue
        sky[ids]=values/count
        sky[ref]=(values[None,:]-tan[ref])/(count-1)
    sky-=np.einsum('ij,ij->i',sky,u)[:,None]*u
    rng=np.random.default_rng(SEED+1);partner=np.full(len(u),-1,'i4')
    for mode in (~fit,fit):
        # Exact permutation of active targets within each split. Singletons fall back to coarser time/horizon cells.
        choices=np.flatnonzero(mode&active)
        for grouping in [day6*4+h,(day6//4)*4+h,h,np.zeros(len(u),'i4')]:
            pending=choices[partner[choices]<0]
            for v in np.unique(grouping[pending]):
                q=pending[grouping[pending]==v]
                if len(q)<2:continue
                order=rng.permutation(q);partner[order]=np.roll(order,1)
    # A single remaining direction cannot derange. Leave it zero and state the count.
    used=partner>=0;j=partner[used];a=u[j];b=u[used]
    transported=np.zeros_like(tan)
    moved=tan[j]-np.einsum('ij,ij->i',tan[j],b)[:,None]/(1+np.einsum('ij,ij->i',a,b))[:,None].clip(1e-8)*(a+b)
    transported[used]=moved
    assert np.allclose(np.einsum('ij,ij->i',b,moved),0,atol=1e-8) and np.allclose(np.linalg.norm(moved,axis=1),1,atol=1e-7)
    report={}
    for tag,z in [('fit',fit),('held',~fit)]:
        keep=z&used;j=partner[keep]
        report[tag]={'available_movements':int((z&active).sum()),'deranged':int(keep.sum()),'same_six_hour_window':float((day6[j]==day6[keep]).mean()),
             'same_horizon_bin':float((h[j]==h[keep]).mean()),'same_user_count':int((j==np.flatnonzero(keep)).sum())}
    return transported,sky,report


def action_reappearance(ids,fit,pair,start,ns,ff,items,lab):
    """Source-held-only check for a literal anchor positive in verified subsequent historical actions."""
    from experiments.target_039.retrieval.action_coverage.collect import anchored_prefix,history,HISTORY
    roster=pl.read_parquet(WORK/'roster.parquet',columns=['feed_id','next_feed_id'])
    heldids=pl.Series(ids[~fit]).implode()
    transfer=roster.filter(pl.col('feed_id').is_in(heldids))
    older=(pl.scan_parquet(WORK/'anchors.parquet').select('feed_id',*HISTORY).filter(pl.col('feed_id').is_in(heldids)).collect())
    earlier={r['feed_id']:history(r) for r in older.iter_rows(named=True)}
    later_path=Path('/tmp/avito-prospective-choices/later.parquet')
    future=(pl.scan_parquet(later_path).select('feed_id',*HISTORY).filter(pl.col('feed_id').is_in(transfer['next_feed_id'].implode())).collect())
    after={r['feed_id']:history(r) for r in future.iter_rows(named=True)}
    result=np.zeros(len(ids),'i1');pstatus=np.zeros(len(ids),'i1')
    lookup=dict(transfer.iter_rows())
    for j in np.flatnonzero(~fit):
        feed=int(ids[j]);before=earlier[feed];more=anchored_prefix(before,after[lookup[feed]])
        if more is None:continue
        current=set(k for k,_,_ in before if k>0)
        appeared={k for k,_,_ in more if k>0 and k not in current}
        sl=slice(start[j],start[j]+ns[j]); positives=set(items[sl][lab[sl]>0].tolist())
        result[j]=2 if appeared.intersection(positives) else 1
        p=pair['pair_pos'][j]
        if p>=0:pstatus[j]=2 if int(items[p]) in appeared else 1
    return result,pstatus


def evaluate():
    chosen,ids=freeze()
    with np.load(WORK/'train.npz') as z:
        offset=z['offset']; ns=np.diff(offset)[chosen];start=np.r_[0,np.cumsum(ns[:-1],dtype='i8')];end=start+ns
        global_rows=np.concatenate([np.arange(offset[i],offset[i+1]) for i in chosen])
        item=z['item'][global_rows];index=z['cand_idx'][global_rows];lab=z['target'][global_rows];slots=z['slot'][global_rows]
        ts=z['ts'][chosen];hours=(z['next_ts'][chosen].astype('i8')-ts)/3600;fit=~z['held'][chosen]
        u=units(z['user'][chosen]);v=units(z['next_user'][chosen])
        pair={}
        for name in ('pair_pos','pair_neg','pair_hard'):
            raw=z[name][chosen];pair[name]=np.where(raw>=0,start+raw-offset[chosen],-1)
    assert (fit.sum(),(~fit).sum())==(4000,3500) and len(np.unique(ids))==7500
    ff=np.repeat(ids,ns)
    frame=pl.DataFrame({'feed_id':ff,'item_id':item}).join(pl.read_parquet(CACHE/'scores.parquet'),on=['feed_id','item_id'],
                  how='left',validate='1:1',maintain_order='left')
    assert frame['native'].null_count()==0 and len(frame)==len(global_rows)
    native=frame['native'].to_numpy();rho=np.einsum('ij,ij->i',u,v).clip(-1,1)
    displacement=v-rho[:,None]*u;norm=np.linalg.norm(displacement,axis=1)
    tangent=displacement/norm[:,None].clip(1e-9);tangent[norm<1e-9]=0
    shuffle,clock,donor=controls(u,tangent,ts,hours,fit)
    signals={k:np.empty(len(index),'f4') for k in ARMS};owner=np.repeat(np.arange(len(chosen)),ns)
    vectors=embeddings(RAW_TRAIN)
    for l in range(0,len(index),8192):
        r=min(l+8192,len(index));where=owner[l:r];ix=index[l:r]
        vec=units(vectors[ix.clip(0)]);vec[ix<0]=0
        for k,m in [('tangent',tangent),('shuffle',shuffle),('clock',clock),('oldcos',u)]:
            signals[k][l:r]=np.einsum('ij,ij->i',vec,m[where])
    scores={'native':native};weights={}
    assert (np.add.reduceat(lab,start)>0).all()
    for k,sg in signals.items():
        scores[k],w=calibration(native.astype(float),sg.astype(float),lab,ff,np.repeat(fit,ns),start,ns)
        weights[k]={a:float(b) for a,b in w.items()}
    nd={};top={}
    for k,s in scores.items():nd[k],top[k]=ranked_metrics(s,ff,item,lab)
    official=official_scorer();checked={}
    for k,s in scores.items():
        hold=np.repeat(~fit,ns)
        judge=official(pl.DataFrame({'feed_id':ff[hold],'target':lab[hold],'score':s[hold]}))
        error=float(abs(judge['ndcg']-nd[k][~fit].mean()));assert error<1e-12
        checked[k]=error
    # Same checkpoint and same complete raw slates in the independent bracketed experiment, where available.
    bracket=Path('/tmp/avito-bracketed-choices')
    with np.load(bracket/'r02-source.npz') as z:bf=z['feed'];bl=z['logits']
    q=pl.read_parquet(bracket/'triples.parquet',columns=['feed_id','p_item_id','q_item_id','r_item_id','out_item_id']).sort('feed_id')
    assert np.array_equal(q['feed_id'].to_numpy(),bf)
    ids_common=np.intersect1d(bf,ids);bi=np.searchsorted(bf,ids_common)
    wanted=q[bi].select(pl.exclude('feed_id')).to_numpy()
    delta=[]
    for i,requests,ref in zip(np.searchsorted(ids,ids_common),wanted,bl[bi],strict=True):
        sl=slice(start[i],end[i]);code=item[sl];keep=(code[:,None]==requests[None,:])
        assert (keep.sum(0)==1).all();delta.extend(native[sl][keep.argmax(0)]-ref)
    assert len(delta)>0 and np.abs(delta).max()<1e-4
    def values(mask):
        stats={}
        for k in scores:stats[k]={'ndcg':float(nd[k][mask].mean())}
        compares={}
        for x,y in [('tangent','native'),('oldcos','native'),('shuffle','native'),('clock','native'),
                     ('tangent','oldcos'),('tangent','shuffle'),('tangent','clock')]:
            a=nd[x][mask]-nd[y][mask];px=lab[top[x][mask]];py=lab[top[y][mask]]
            compares[x+'_vs_'+y]={'delta_ndcg':float(a.mean()),'feeds_helped':int((a>1e-12).sum()),'feeds_harmed':int((a< -1e-12).sum()),
                                  'top1_fixed':int(((px==1)&(py==0)).sum()),'top1_lost':int(((px==0)&(py==1)).sum())}
        return {'feeds':int(mask.sum()),'candidates':int(ns[mask].sum()),'arms':stats,'comparisons':compares}
    has=pair['pair_pos']>=0
    def close(k):return has&(np.abs(signals['oldcos'][pair['pair_pos']]-signals['oldcos'][pair[k]])<=.05)&(np.abs(slots[pair['pair_pos']].astype(int)-slots[pair[k]])<=12)
    scopes={'all':~fit,'le24h':(~fit)&(hours<=24),'le1h':(~fit)&(hours<=1),'has_hard_pair':(~fit)&has,
            'hard_caliper':(~fit)&close('pair_hard'),'hard_caliper_le24h':(~fit)&close('pair_hard')&(hours<=24),
            'hard_caliper_le1h':(~fit)&close('pair_hard')&(hours<=1)}
    quality={k:values(sel) for k,sel in scopes.items()}
    pairs={}
    for key in ('pair_neg','pair_hard'):
        parts={}
        for name,condition in [('all',np.ones(len(ids),bool)),('le24h',hours<=24),('le1h',hours<=1),('caliper',close(key)),
                ('caliper_le24h',close(key)&(hours<=24)),('caliper_le1h',close(key)&(hours<=1))]:
            mask=(~fit)&has&condition
            p=pair['pair_pos'][mask];neg=pair[key][mask];assert (lab[p]==1).all() and (lab[neg]==0).all()
            hit={k:s[p]>s[neg] for k,s in scores.items()}
            stats={k:{'correct':int(x.sum()),'fraction':float(x.mean()),'fixed_vs_native':int((x&~hit['native']).sum()),
                     'harmed_vs_native':int((~x&hit['native']).sum())} for k,x in hit.items()}
            vs={}
            for ref in ('oldcos','shuffle','clock'):
                vs[ref]={'fixed':int((hit['tangent']&~hit[ref]).sum()),'harmed':int((~hit['tangent']&hit[ref]).sum())}
            parts[name]={'pairs':len(p),'arms':stats,'tangent_compared_to':vs}
        pairs[key]=parts
    # Post-hoc mechanistic description with genuine endpoint histories, never used to fit a ranker or weight.
    status,positivestatus=action_reappearance(ids,fit,pair,start,ns,ff,item,lab)
    leakage={}
    for key,ind in [('unresolved_history_alignment',(~fit)&(status==0)),('aligned_positive_reappeared',(~fit)&(status==2)),
                    ('aligned_no_positive_reappeared',(~fit)&(status==1))]:
        if ind.any():leakage[key]=values(ind)
    leakage['hard_choice']= {}
    for display,state in [('aligned_pos_reappeared',2),('aligned_pos_did_not_reappear',1)]:
        g=(~fit)&has&(positivestatus==state)
        p=pair['pair_pos'][g];q=pair['pair_hard'][g]
        if not len(p):continue
        b=scores['native'][p]>scores['native'][q];zt=scores['tangent'][p]>scores['tangent'][q]
        leakage['hard_choice'][display]={'pairs':len(p),'native_accuracy':float(b.mean()),'tangent_augmented_accuracy':float(zt.mean()),
                                         'fixed':int((zt&~b).sum()),'harmed':int((b&~zt).sum())}
    stats={'post_hoc_literal_positive_in_future_history':leakage,'seed':SEED,'roster':'lowest predeclared SplitMix64(feed_id xor seed) among nonzero before and after vectors, no selection on labels',
      'fit':int(fit.sum()),'held':int((~fit).sum()),'candidates':len(global_rows),'checkpoint':'native r02 seed 42, full slate, 256 events, official numeric context and shard-excluded priors',
      'limitation':'Source anchor slates can have been seen by the frozen r02 production pretraining pipeline. Source-only hindsight, no claim of improvement on official validation or test.',
      'calibration':'Two coefficients per arm, production-fit only, listwise objective across 4000 entire slates, frozen on 3500 independent held buyers. True tangent uses their future state exclusively for diagnostic.',
      'shuffle':donor,'clock':'Source-fit-only mean tangent direction in 6-hour UTC time-of-day by duration bucket, leave-one-out for fit. Project into anchor tangent plane.',
      'held_price_of_access_to_future_state':quality,'paired_choices':pairs,'weights':weights,'official_ndcg_absolute_error':checked,
      'previous_independent_r02_cache':{'overlapping_feeds':len(ids_common),'compared_logits':len(delta),'max_abs':float(np.max(np.abs(delta)))},
      'source_pack_sha256':digest(WORK/'train.npz'),'native_logits_sha256':digest(CACHE/'scores.parquet')}
    (HERE/'native-oracle.json').write_text(json.dumps(stats,indent=2)+'\n')
    print('overall',quality['all'],'hard choices',pairs['pair_hard']['all'],'weights',weights,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('phase',choices=['stage','score','evaluate']);cli.add_argument('--device',default='cuda')
    args=cli.parse_args()
    if args.phase=='stage':stage()
    elif args.phase=='score':score(args.device)
    else:evaluate()

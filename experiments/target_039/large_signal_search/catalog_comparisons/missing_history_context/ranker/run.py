"""Apply three alternative reconstructions to exactly the same missing history occurrences."""
import argparse
import json
from pathlib import Path
import numpy as np
import polars as pl
import torch
from experiments.target_039.position_permutation.refit import train as original
from ....production_budget_audit.forward.replay import layout
from ....production_budget_audit.evaluation.score import inputs, map_to_archive, assess, compare, official_scorer, digest
from neural_data import FeedData

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-missing-history-context')
PRED=WORK/'ranker'
ARMS=('real','sham','center')
KEYS=['feed_id','item_id']


def bind(data,raw_root,folder,masked):
    fields=['history__item_id','history__item_id__embedding_idx','history__category_id','history__event_type','history__event_source']
    src=pl.read_parquet(str(raw_root/'impressions/*.parquet'),columns=['feed_id','timestamp',*fields]).sort('timestamp','feed_id')
    np.testing.assert_array_equal(src['feed_id'],data.feeds['feed_id'])
    src=src.select(pl.col(name).list.head(data.history_limit) for name in fields)
    lengths=src[fields[0]].list.len().to_numpy()
    np.testing.assert_array_equal(lengths,np.diff(data.history_offsets))
    hist=src.filter(pl.col(fields[0]).list.len()>0).explode(fields)
    for raw,attr in zip(fields[2:],('category','type','source')):
        np.testing.assert_array_equal(hist[raw],data.history_codes[attr].numpy())
    missing=hist[fields[1]].to_numpy()<0
    assert not data.history_items.numpy()[missing].any()
    ids=hist[fields[0]].to_numpy()
    prefix='masked-' if masked else ''
    items=np.load(folder/(prefix+'items.npy'))
    counts=np.load(folder/(prefix+'n_donors.npy'))
    assert len(items)==len(counts) and len(items)>0 and np.all(np.diff(items)>0)
    ix=np.searchsorted(items,ids).clip(max=len(items)-1)
    eligible=(~missing if masked else missing)
    use=eligible & (ids>0) & (items[ix]==ids) & (counts[ix]>=2)
    lookup=np.full(len(ids),-1,'i4')
    lookup[use]=ix[use]
    vectors={k:np.load(folder/(prefix+k+'.npy'),mmap_mode='r') for k in ARMS}
    for v in vectors.values():
        assert v.shape==(len(items),128) and np.isfinite(v).all()
    active=np.unique(ix[use])
    assert all(np.all(np.linalg.norm(v[active],axis=1)>0) for v in vectors.values())
    audit=dict(raw_occurrences=len(ids),missing=int(missing.sum()),loads=int(use.sum()),unique_ids=len(active),
               pseudo_source={k:digest(folder/(prefix+k+'.npy')) for k in ('items','n_donors',*ARMS)})
    if masked:
        vectors['zero']=None
    return lookup,vectors,audit


@torch.inference_mode()
def forward(device,split,masked):
    assert not masked or split=='val'
    tag='masked' if masked else split
    dest=PRED/tag
    dest.mkdir(exist_ok=True,parents=True)
    original.set_libraries(device)
    state=original.load_state(666)
    if split=='val':
        raw_root=original.VAL
        data=original.prepare_validation(state)[0]
    else:
        raw_root=Path('/tmp/avito-ml-cup-2026/neural-raw/test')
        data=FeedData(raw_root,history_limit=256,features=original.FEATURES/split,
                      prior_table=original.PRIOR,feature_names=state['feature_names'])
    keys, order, reference, fold, _, checkpoints, waves=layout(data,split)
    keys.write_parquet(dest/'keys.parquet')
    lookup,vectors,audit=bind(data,raw_root,WORK/split,masked)
    size=np.diff(data.offsets)
    hn=np.diff(data.history_offsets)
    feeds=np.r_[0,np.cumsum((lookup>=0).astype('i4'),dtype='i4')]
    counts=feeds[data.history_offsets[1:]]-feeds[data.history_offsets[:-1]]
    used_per_row=np.repeat(counts,size)[order]
    results={k:np.empty(len(keys),'f4') for k in ('native',*vectors)}
    for fold_id,checkpoint in checkpoints.items():
        p=torch.load(checkpoint,map_location='cpu',weights_only=True)
        data.set_normalization(p['normalization'])
        ranker=original.model_from(p,device).eval()
        roster=np.flatnonzero(fold==fold_id)
        roster=roster[np.lexsort((hn[roster],size[roster]//32,hn[roster]//32))]
        for start in range(0,len(roster),24):
            ids=roster[start:start+24]
            rows=np.concatenate([np.arange(data.offsets[h],data.offsets[h+1]) for h in ids])
            orig=original.device_batch([data[int(h)] for h in ids],device)
            orig.pop('target',None)
            slots=[lookup[data.history_offsets[h]:data.history_offsets[h+1]] for h in ids]
            valid=np.concatenate(slots)
            bidx=np.repeat(np.arange(len(ids)),hn[ids])[valid>=0]
            hidx=np.concatenate([np.arange(hn[h]) for h in ids])[valid>=0]
            idx=valid[valid>=0]
            where=(torch.as_tensor(bidx,device=device),torch.as_tensor(hidx,device=device))
            native=ranker(orig)[~orig['candidate_padding']].float().cpu().numpy()
            results['native'][rows]=native
            for k,v in vectors.items():
                if len(idx)==0:
                    results[k][rows]=native
                    continue
                histories=orig['history_embeddings'].clone()
                if not masked:
                    assert not torch.count_nonzero(histories[where])
                histories[where]=0. if v is None else torch.tensor(v[idx],device=device,dtype=histories.dtype)
                output=ranker({**orig,'history_embeddings':histories})
                results[k][rows]=output[~orig['candidate_padding']].float().cpu().numpy()
    for k,v in results.items():
        val=v[order]
        assert np.isfinite(val).all()
        # GPU computation can use a different kernel for a different batch. All four
        # arms here use the very same batch, so uncovered rows must match exactly.
        np.testing.assert_array_equal(val[used_per_row==0],results['native'][order][used_per_row==0])
        np.save(dest/(k+'.npy'),val)
    zero=reference['score'].to_numpy()
    audit['native_archive_rmse']=float(np.mean((results['native'][order]-zero)**2)**.5)
    assert audit['native_archive_rmse']<1e-5
    audit['eligible_by_wave']={w:int(np.unique(keys['feed_id'].to_numpy()[m & (used_per_row>0)]).size) for w,m in waves.items()}
    (HERE/(tag+'-forward.json')).write_text(json.dumps(audit,indent=2)+'\n')
    print(audit['eligible_by_wave'],flush=True)


def evaluate():
    f,i,y,b,archive,masks=inputs()
    keys=pl.read_parquet(PRED/'val/keys.parquet')
    np.testing.assert_array_equal(f,keys['feed_id'])
    np.testing.assert_array_equal(i,keys['item_id'])
    values={k:np.load(PRED/'val'/(k+'.npy')).astype('f8') for k in ('native',*ARMS)}
    pairs={'real':('real','native'),'sham':('sham','native'),'center':('center','native'),
           'real_vs_sham':('real','sham'),'real_vs_center':('real','center')}
    delta={}
    for k,(left,right) in pairs.items():
        alternative=(archive.astype('f8')+(values[left]-values[right])).astype('f4')
        delta[k]=(map_to_archive(alternative,archive,f,i).astype('f8')-archive)/3.
    m=masks['cal']
    scores={}
    grid=[0.,.5,1.,3.]
    for w in grid:
        v=(b[m].astype('f8')+w*delta['real_vs_sham'][m]).astype('f4')
        scores[w]=float(assess(v,f[m],i[m],y[m])['ndcg'].mean())
    weight=max(grid,key=scores.get)
    results={}
    judge=official_scorer()
    for phase,m in masks.items():
        ff,ii,yy,base=f[m],i[m],y[m],b[m]
        prior=assess(base,ff,ii,yy,judge)
        wave={}
        for expr,dose in [('unit',1.),('selected',weight)]:
            v={k:assess((base.astype('f8')+dose*x[m]).astype('f4'),ff,ii,yy,judge) for k,x in delta.items()}
            wave[expr]={k:compare(s,prior,yy) for k,s in v.items()}
            wave[expr]['real_relative_to_sham']=compare(v['real'],v['sham'],yy)
        results[phase]=wave
    (HERE/'results.json').write_text(json.dumps(dict(weight=weight,calibration=scores,waves=results),indent=2)+'\n')
    print(weight,{p:r['unit']['real_vs_sham']['delta'] for p,r in results.items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['forward','evaluate'])
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--split',choices=['val','test'],default='val')
    parser.add_argument('--masked',action='store_true')
    args=parser.parse_args()
    forward(args.device,args.split,args.masked) if args.command=='forward' else evaluate()

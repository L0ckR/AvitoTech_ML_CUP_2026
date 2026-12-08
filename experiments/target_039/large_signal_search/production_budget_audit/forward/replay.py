"""Run frozen seed 666 on archived candidate features or three keyed replacement priors."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import polars as pl
import torch

from experiments.target_039.position_permutation.refit import train as native
from experiments.target_039.retrieval.measure import FIT_END, OOF, R02
from neural_data import FeedData

HERE=Path(__file__).resolve().parent
ROOT=Path('/tmp/avito-production-budget-audit')
WORK=ROOT/'forward'
KEYS=['feed_id','item_id']
COLS=['item_log_views','item_engagement','item_log_history_users']
RELEASE=R02/'seed-666'
SPLITS=Path('/tmp/avito-metric-policy/data.npz')


def digest(p):
    with p.open('rb') as fh:return hashlib.file_digest(fh,'sha256').hexdigest()


def write(p,x):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n');os.replace(tmp,p)


def table_name(arm):
    if arm.startswith('panel') and len(arm)==6 and arm[-1] in '01234567':return 'panel8_'+arm[-1]
    return arm


def archive(split):
    if split=='val':
        a=pl.read_parquet(OOF/'oof_nn_seed-666.parquet')
        b=pl.read_parquet(RELEASE/'validation_predictions.parquet').select(a.columns)
        return pl.concat([a,b]).sort(KEYS)
    return pl.read_parquet(RELEASE/'submission.parquet').sort(KEYS)


def layout(d,split):
    keyed=d.keys.select(KEYS).with_row_index('saved_row').sort(KEYS)
    order=keyed['saved_row'].to_numpy()
    assert not keyed.select(KEYS).is_duplicated().any()
    keys=keyed.select(KEYS)
    reference=archive(split)
    assert reference.select(KEYS).cast(keys.schema).equals(keys)
    pt=native.TEACHER/'seed-666/model.pt'
    if split=='val':
        df=pl.read_parquet(OOF/'folds.parquet')
        roster=d.feeds.join(df.select('feed_id','fold','user_group'),on='feed_id',how='left',validate='1:1',maintain_order='left')
        fold=roster['fold'].fill_null(3).to_numpy()
        assert np.array_equal(fold==3,d.feeds['timestamp'].to_numpy()>FIT_END)
        assert len(set(df['user_group'].to_numpy()))==df.group_by('user_group').agg(pl.col('fold').n_unique().alias('n')).filter(pl.col('n')==1).height
        np.testing.assert_array_equal(reference['target'],d.targets.numpy()[order])
        cp={g:OOF/f'oof-nn-seed-666-fold-{g}.pt' for g in range(3)}
    else:
        fold=np.full(len(d),3);cp={}
    cp[3]=pt
    fullrow=np.repeat(fold,np.diff(d.offsets))[order]
    with np.load(SPLITS) as src:
        if split=='val':
            for k,n in zip(KEYS,['f','i']):np.testing.assert_array_equal(keys[k],src[n])
            waves={k:np.repeat(src[k],np.diff(src['off'])) for k in ['fit','cal','early','late']}
        else:waves={'test':np.ones(len(keys),bool)}
    return keys,order,reference,fold,fullrow,cp,waves


def compare(key,original,replay,waves,y=None):
    from experiments.target_039.large_signal_search.target_guided_updates.evaluate import assess
    f=key['feed_id'].to_numpy();i=key['item_id'].to_numpy()
    results={}
    for wave,use in waves.items():
        a=original[use];b=replay[use];diff=b.astype('f8')-a
        ff=f[use];ii=i[use];yy=y[use] if y is not None else np.zeros(len(ff),'i1')
        asort=assess(a,ff,ii,yy);bsort=assess(b,ff,ii,yy)
        desc=dict(feeds=len(asort['top']),items=len(a),exact=int(np.sum(a==b)),max=float(np.max(abs(diff))),
             rms=float(np.sqrt(np.mean(diff**2))),p999=float(np.quantile(abs(diff),.999)),
             different_ranks=int(np.sum(asort['rank']!=bsort['rank'])),different_first=int(np.sum(asort['top']!=bsort['top'])))
        if y is not None:desc.update(changed_positive_rank=int(np.sum((yy>0)&(asort['rank']!=bsort['rank']))),
            delta_ndcg=float(np.mean(bsort['ndcg']-asort['ndcg'])))
        results[wave]=desc
    return results


@torch.inference_mode()
def run(args):
    WORK.mkdir(exist_ok=True,parents=True)
    native.set_libraries(args.device);torch.set_num_threads(6 if args.device=='cpu' else 2)
    state=native.load_state(666)
    d=native.prepare_validation(state)[0] if args.split=='val' else FeedData(
        Path('/tmp/avito-ml-cup-2026/neural-raw/test'),history_limit=256,features=native.FEATURES/'test',prior_table=native.PRIOR,feature_names=state['feature_names'])
    assert native.PRIOR_SUM==digest(native.PRIOR)
    keys,inv,archive_,fold,rowfold,cp,waves=layout(d,args.split)
    keys.write_parquet(WORK/f'{args.split}-keys.parquet')
    terms=np.unique(d.keys['item_id'].to_numpy())
    pos=np.searchsorted(terms,d.keys['item_id'].to_numpy()).astype('i4')
    cols=[d.feature_names.index(k) for k in COLS]
    assert len(cols)==3 and len(d.feature_names)==33
    sources={};statistics={}
    if any(arm!='native' for arm in args.arms):
        supplied=ROOT/args.split
        assert pl.read_parquet(supplied/'keys.parquet').select(KEYS).cast(keys.schema).equals(keys)
        np.testing.assert_array_equal(np.load(supplied/'terms.npy'),terms)
        old=np.load(supplied/'old8.npy',mmap_mode='r')
        verify=d.features[:,cols].numpy();np.testing.assert_array_equal(verify,old[pos])
        for arm in args.arms:
            if arm!='native':
                values=np.load(supplied/(table_name(arm)+'.npy'),mmap_mode='r')
                assert values.shape==(len(terms),3) and values.dtype==np.float32 and np.isfinite(values).all()
                sources[arm]=values
                if arm=='panel0':np.testing.assert_array_equal(values,np.load(supplied/'real8.npy',mmap_mode='r'))
                delta=values[pos].astype('f8')-old[pos]
                statistics[arm]=dict(unique_items=len(terms),row_changed_per_field=(delta!=0).sum(0).tolist(),row_rms_delta=np.sqrt((delta*delta).mean(0)).tolist(),max_abs_delta=np.abs(delta).max(0).tolist(),raw_candidate_means=values[pos].mean(0,dtype='f8').tolist())
    widths=np.diff(d.offsets)
    hh=np.diff(d.history_offsets)
    prediction={n:np.full(len(keys),np.nan,'f4') for n in args.arms}
    input_audit={}
    for g,path in cp.items():
        p=torch.load(path,weights_only=True,map_location='cpu')
        assert p['feature_names']==d.feature_names and p['epoch']==5
        d.set_normalization(p['normalization']);center,scale=d.normalization
        model=native.model_from(p,args.device).eval()
        selected=np.flatnonzero(fold==g)
        # The model has masked, order-insensitive candidate attention. Sorting
        # batches by width reduces padding while preserving all source rows.
        selected=selected[np.lexsort((hh[selected],widths[selected]//32,hh[selected]//32))]
        checks={}
        for arm in args.arms:checks[arm]=[0,0,0.]
        for start in range(0,len(selected),args.batch):
            ids=selected[start:start+args.batch]
            rows=np.concatenate([np.arange(d.offsets[i],d.offsets[i+1]) for i in ids])
            batch=native.device_batch([d[int(k)] for k in ids],args.device)
            batch.pop('target',None)
            numeric=batch['candidate_features']
            live=~batch['candidate_padding']
            posrows=pos[rows]
            for arm in args.arms:
                if arm=='native':
                    adjusted=numeric
                else:
                    adjusted=numeric.clone()
                    raw=torch.from_numpy(np.array(sources[arm][posrows]))
                    standardized=(raw-center[cols])/scale[cols]
                    clipped=standardized.clamp(-10,10)
                    flat=adjusted[live];previous=flat[:,cols].clone()
                    flat[:,cols]=clipped.to(args.device);adjusted[live]=flat
                    checks[arm][0]+=int((standardized.abs()>10).sum())
                    checks[arm][1]+=int((flat[:,cols]!=previous).any(1).sum())
                    checks[arm][2]=max(checks[arm][2],float((flat[:,cols]-previous).abs().max()))
                    if start==0:
                        np.testing.assert_array_equal(adjusted[live][:,[i for i in range(33) if i not in cols]].cpu(),numeric[live][:,[i for i in range(33) if i not in cols]].cpu())
                batch['candidate_features']=adjusted
                pred=model(batch)[live].float().cpu().numpy()
                prediction[arm][rows]=pred
        input_audit[str(g)]=checks
        print(args.split,'fold',g,len(selected),'done',flush=True)
    labels=archive_['target'].to_numpy() if args.split=='val' else None
    ref=archive_['score'].to_numpy()
    for arm,values in prediction.items():
        value=values[inv]
        assert np.isfinite(value).all()
        path=WORK/f'{args.split}-{arm}.npy';tmp=path.with_suffix('.partial.npy');np.save(tmp,value);os.replace(tmp,path)
        meta=dict(split=args.split,arm=arm,dtype='float32',device=args.device,torch=torch.__version__,
            released_device='Tesla T4',archived_prior_sha256=native.PRIOR_SUM,columns=COLS,column_indices=cols,normalization='archive fp32 subtract / scale, clamp [-10,10]',
            fold_paths={str(g):dict(path=str(p),sha256=digest(p),feeds=int(np.sum(fold==g))) for g,p in cp.items()},
            scored=len(values),keys_sha256=digest(WORK/f'{args.split}-keys.parquet'),prediction_sha256=digest(path),
            keyed_table_sha256=digest(ROOT/args.split/(table_name(arm)+'.npy')) if arm in sources else None,prior_changes={g:checks[arm] for g,checks in input_audit.items()},raw_changes=statistics.get(arm),
            roster_sha256=digest(OOF/'folds.parquet'),archive_files={str(a):digest(a) for a in ([OOF/'oof_nn_seed-666.parquet',RELEASE/'validation_predictions.parquet'] if args.split=='val' else [RELEASE/'submission.parquet'])})
        if arm not in ('native','old8'):
            before=np.load(WORK/f'{args.split}-native.npy')
            diff=value.astype('f8')-before
            meta['raw_prediction_deltas_to_native']={k:dict(rows=int(mask.sum()),changed=int((diff[mask]!=0).sum()),p50_abs=float(np.quantile(abs(diff[mask]),.5)),p95_abs=float(np.quantile(abs(diff[mask]),.95)),rms=float(np.sqrt(np.mean(diff[mask]**2))),max_abs=float(np.max(abs(diff[mask])))) for k,mask in waves.items()}
        if arm in ('native','old8'):
            meta['archive_agreement']=compare(keys,ref,value,waves,labels)
            if arm=='old8' and (WORK/f'{args.split}-native.npy').exists():
                arr=np.load(WORK/f'{args.split}-native.npy');meta['exact_to_native']=int(np.sum(arr==value))
            print('agreement',arm,meta['archive_agreement'],flush=True)
        write(HERE/f'{args.split}-{arm}.json',meta)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda',choices=['cpu','cuda']);p.add_argument('--batch',type=int,default=24)
    p.add_argument('--split',default='val',choices=['val','test']);p.add_argument('--arms',nargs='+',default=['native']);run(p.parse_args())

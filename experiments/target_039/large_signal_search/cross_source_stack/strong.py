"""Build keyed logits from fixed production-trained checkpoints, without target fitting."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
from experiments.neural_fulltrain_20261117.compare import digest
from ..supervised_item_identity.crossed_context.evaluate import save
from ..target_guided_updates.consensus.evaluate import inputs

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-cross-source-stack')
R02=Path('/tmp/avito-fulltrain/results/train-r02')
SEEDS=(42,666,2026)
HSTU=Path('/tmp/avito-sequential-transducer')
TREE=Path('/tmp/avito-all-shards-boost')
KEY=['feed_id','item_id']
HROOT=HERE.parent/'sequential_transducer'
CBROOT=HERE.parent/'all_shards_boost'
PREDROOT=HSTU/'predictions'
CACHED={666:Path('/tmp/avito-observation-neural-039/validation.parquet'),42:Path('/tmp/avito-cross-seed-latents-039/seed42-keys.parquet')}


def read(path):
    return json.loads(path.read_text())


def r02_forward(split,seeds,threads=4):
    import torch
    from neural_train import predictions
    from ..r02_tuning.run import VAL,FEATURES
    from experiments.target_039.observation_model.neural_cache import load_data
    from experiments.target_039.checkpoint_bridge.measure import model_of
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    root=VAL if split=='val' else Path('/tmp/avito-ml-cup-2026/neural-raw/test')
    data=None;old=None
    for seed in seeds:
        path=R02/f'seed-{seed}/pretrained.pt'
        ck=torch.load(path,map_location='cpu',weights_only=True)
        assert ck['epoch']==0
        if data is None:
            data=load_data(root,FEATURES.parent/split,ck)
            old=ck
            order=np.argsort(np.diff(data.offsets)+np.diff(data.history_offsets),kind='stable')
        elif old is not None:
            assert all(ck[k]==old[k] for k in ('model_params','feature_names','normalization'))
        print('Evaluating fixed r02',split,seed,len(data),flush=True)
        frame=predictions(model_of(ck),data,order,SimpleNamespace(batch_size=32,device='cpu')).sort(KEY)
        output=WORK/f'r02-pretrained-{seed}-{split}.parquet'
        temp=output.with_suffix('.partial');frame.write_parquet(temp);temp.replace(output)
        save(output.with_suffix('.json'),dict(checkpoint_sha256=digest(path),rows=len(frame),keys=len(data),prediction_sha256=digest(output)))
        print('Saved',output,flush=True)


def hstu_test():
    import torch
    from ..sequential_transducer import data
    from ..sequential_transducer.adapt import Combined,export
    from ..sequential_transducer.batches import GPUBlock
    from ..sequential_transducer.model import Ranker
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type=='cpu':torch.set_num_threads(4)
    d=Combined('test');block=GPUBlock(d,device);bank=torch.tensor(data.vectors('test'),device=device)
    for arm in ('hstu','softmax','hstu_noaux'):
        model=Ranker(arm).to(device)
        ck=HSTU/'weights/512'/f'{arm}-42-source.pt'
        model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True),strict=True)
        path=WORK/f'{arm}-42-source-test.parquet'
        r=export(model,d,block,bank,device,path)
        save(path.with_suffix('.json'),dict(**r,source_sha256=digest(ck)))


def canonical(split):
    if split=='val':
        d,meta=inputs()
        return pl.DataFrame({'feed_id':d['f'],'item_id':d['i'],'target':d['y']}),d
    path=Path('/tmp/avito-ml-cup-2026/neural-raw/test/sample_submission.parquet')
    return pl.read_parquet(path,columns=KEY).sort(KEY),{}


def checked(frame,key,value):
    frame=frame.sort(KEY)
    k=KEY+(['target'] if 'target' in frame.columns and 'target' in key.columns else [])
    assert len(key)==len(frame) and frame.select(k).cast(key.select(k).schema).equals(key.select(k))
    v=frame[value].to_numpy().astype('f4')
    assert np.isfinite(v).all() and not frame[value].null_count()
    return v


def booster(split,keys):
    from catboost import CatBoostRanker,Pool
    path=TREE/split
    if split=='test' and not(path/'done').is_file():
        from ..all_shards_boost.stage import stage
        stage(split)
    feed=np.load(path/'feed.npy');offset=np.load(path/'offsets.npy');item=np.load(path/'item.npy')
    np.testing.assert_array_equal(np.repeat(feed,np.diff(offset)),keys['feed_id'])
    np.testing.assert_array_equal(item,keys['item_id'])
    cb=TREE/'gpu-all512/ranker.cbm';m=CatBoostRanker().load_model(str(cb))
    x=np.load(path/'x.npy',mmap_mode='r')
    assert x.shape==(len(item),60)
    score=m.predict(x,thread_count=3).astype('f4')
    prep=Path('/tmp/avito-ml-cup-2026/prep-r01-output/features')/split
    root=Path('/tmp/avito-ml-cup-2026/main-train-r01')
    cb16=root/'baseline.cbm';org=CatBoostRanker().load_model(str(cb16))
    df=pl.scan_parquet(str(prep/'*.parquet')).select(*KEY,*org.feature_names_).sort(KEY).collect()
    assert df.select(KEY).cast(keys.select(KEY).schema).equals(keys.select(KEY))
    out=org.predict(Pool(df.select(org.feature_names_),cat_features=['category_id'],thread_count=3),thread_count=3).astype('f4')
    receipt=read(CBROOT/'gpu-all512-fit.json')
    assert receipt['shards']==512 and receipt['rows']==24657359 and receipt['settings']['iterations']==m.tree_count_
    tree16=read(HERE.parent/'catboost_transfer/inventory.json')['archives']['main-train-r01']['models']['baseline']
    assert tree16['model_sha256']==digest(cb16)
    info=dict(full512=dict(checkpoint=str(cb),checkpoint_sha256=digest(cb),source_feeds=receipt['feeds'],training_rows=receipt['rows'],
                           recipe='QuerySoftMax on one observed positive and up to 7 negatives sampled per full source feed; fixed 128 trees, 60 input features',
                           hyperparameters=receipt['settings'],selection='Fixed 128-step full-source fit; no validation eval_set. Recipe developed in earlier investigations on the same competition.',
                           organizer_exact_implementation=False),organizer16=dict(checkpoint=str(cb16),checkpoint_sha256=digest(cb16),
                           source_shards=16,fit_source='production train only',features=9,trees=org.tree_count_,
                           early_stopping='official early wave NDCG@30 selected the tree count; sensitivity only'))
    return score,out,info


def source_users():
    def users(part):
        paths=sorted((HSTU/part).glob('[0-9][0-9][0-9]/uid.npy'))
        assert len(paths)==(512 if part=='train' else 64)
        return np.concatenate([np.load(p) for p in paths])
    val=users('val');test=users('test')
    valid=np.unique(val[val>0]);recipient=np.unique(test[test>0])
    train=users('train')
    with np.load('/tmp/avito-choice-expert/train.npz') as a,np.load('/tmp/avito-choice-scale/added.npz') as b:
        booster=np.r_[a['uid'],b['uid']]
    source16=read(Path('/tmp/avito-ml-cup-2026/main-train-r01/run.json'))['train_files']
    small=np.concatenate([np.load(HSTU/'train'/f"{int(Path(p).name.split('-')[1]):03d}"/'uid.npy') for p in source16])
    data={'r02_source':train,'hstu_family':train[~np.isin(train,valid)],'catboost_source':booster,'organizer16_sensitivity':small}
    return {k:dict(train_feeds=len(v),validation_known_users=int(np.intersect1d(v,valid).size),validation_known_feeds=int(np.isin(v,valid).sum()),
                   test_known_users=int(np.intersect1d(v,recipient).size),test_known_feeds=int(np.isin(v,recipient).sum()),
                   anonymous_source_feeds=int((v==0).sum())) for k,v in data.items()}


def assemble(split):
    keys,d=canonical(split)
    assert not keys.select(KEY).is_duplicated().any()
    values={};r02_meta={}
    for seed in SEEDS:
        checkpoint=R02/f'seed-{seed}/pretrained.pt'
        rp=R02/f'seed-{seed}/run.json';r=read(rp)
        assert r['config']['pretrain_epochs']==1 and r['pretraining']['feeds']==3151208 and len(set(r['pretraining']['parts']))==512
        if split=='val' and seed in CACHED:
            p=CACHED[seed];column='raw'
            record=read(p.parent/('manifest.json' if seed==666 else 'seed42-manifest.json'))
            assert record.get('anchor_sha256',record.get('checkpoint_sha256'))==digest(checkpoint)
            if seed==42:assert record['keys_sha256']==digest(p)
        else:
            p=WORK/f'r02-pretrained-{seed}-{split}.parquet';column='score'
            record=read(p.with_suffix('.json'))
            assert record['checkpoint_sha256']==digest(checkpoint) and record['prediction_sha256']==digest(p)
        values[seed]=checked(pl.read_parquet(p),keys,column)
        r02_meta[seed]=dict(checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),scores_sha256=digest(p),training_sha256=digest(rp))
    pred={'r02_source':np.mean(list(values.values()),axis=0,dtype='f8').astype('f4')}
    pred['catboost_source'],pred['organizer16_sensitivity'],boost_meta=booster(split,keys)
    heads={}
    for arm in ('hstu','softmax','hstu_noaux'):
        archive=read(HROOT/f'adapt-512-{arm}-42.json')
        weights=HSTU/'weights/512'/f'{arm}-42-source.pt'
        ref=archive['source_validation']
        p=PREDROOT/f'{arm}-42-source.parquet' if split=='val' else WORK/f'{arm}-42-source-test.parquet'
        assert archive['source_sha256']==digest(weights)
        if split=='val':assert ref['sha256']==digest(p) and ref['rows']==len(keys)
        else:
            a=read(p.with_suffix('.json'));assert a['sha256']==digest(p) and a['source_sha256']==digest(weights)
        pred[arm+'_source']=checked(pl.read_parquet(p),keys,'score')
        heads[arm]=dict(checkpoint=str(weights),checkpoint_sha256=digest(weights),scores_sha256=digest(p),seed=42,source_shards=512)
    frame=keys.select(KEY).with_columns(*[pl.Series(k,v) for k,v in pred.items()])
    assert frame.null_count().to_numpy().sum()==0
    path=WORK/f'strong-{split}.parquet';tmp=path.with_suffix('.partial')
    frame.write_parquet(tmp,compression='zstd')
    assert frame.equals(pl.read_parquet(tmp));tmp.replace(path)
    note=dict(split=split,file=str(path),sha256=digest(path),rows=len(frame),feeds=frame['feed_id'].n_unique(),
              columns=frame.columns,primary_columns=['r02_source','catboost_source','hstu_source'],source_buyer_overlap=source_users(),
              sensitivity=['softmax_source','hstu_noaux_source','organizer16_sensitivity'],
              r02=r02_meta,r02_aggregation='arithmetic mean of float32 native candidate logits at epoch 0, before randomized fine-tuning; same 512 production shards and exactly one pretraining epoch for all seeds; full r02 production did not exclude every official identity. No randomized target gradients.',
              boost=boost_meta,hstu=heads,hstu_receipt_sha256=digest(HROOT/'source-512-42.json'),
              hstu_procedure='One complete source epoch (512 production shards), seed 42, 3,144,052 source feeds excluding known val buyers. 8,208 known test buyers had previous production impressions. Source checkpoints exported before any target fine-tuning. Structural choices were previously evaluated on these periods.',
              fit_label_note='Only the explicitly labelled organizer16 sensitivity selected its tree count against the official early evaluation interval. All experiments reuse an already studied leaderboard/validation environment.',
              test_reproduction='python -m experiments.target_039.large_signal_search.cross_source_stack.strong test (uses all six frozen channels on canonical test keys).')
    if split=='val':
        from ..target_guided_updates.evaluate import FIT_END,TUNE_END,per_feed_ndcg
        run=read(CBROOT/'gpu-all512-all.json')
        for wave,m in [('early',(d['t']>FIT_END)&(d['t']<=TUNE_END)),('late',d['t']>TUNE_END)]:
            gold=run['waves'][wave]['scores']['standalone']['ndcg']
            actual=float(per_feed_ndcg(d['f'][m],d['y'][m],pred['catboost_source'][m])[1].mean())
            np.testing.assert_allclose(actual,gold,rtol=0,atol=1e-12)
        save(HERE/'strong.json',note)
    else:save(HERE/'strong-test.json',note)
    print(path,note['sha256'],note['columns'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split',choices=('val','test'));a=p.parse_args()
    WORK.mkdir(exist_ok=True)
    if a.split=='val':
        if not (WORK/'r02-pretrained-2026-val.json').exists():r02_forward('val',[2026])
    else:
        need=[s for s in SEEDS if not (WORK/f'r02-pretrained-{s}-test.json').exists()]
        if need:r02_forward('test',need)
        if not all((WORK/f'{k}-42-source-test.json').exists() for k in ('hstu','softmax','hstu_noaux')):hstu_test()
    assemble(a.split)

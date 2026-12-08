"""Compute native r02 logits on complete production feeds for the four selected listings."""
import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import polars as pl

from features import candidate_features
from item_priors import priors_from_impressions
from ..market.graph import RAW_TRAIN, embeddings

HERE = Path(__file__).resolve().parent
WORK = Path('/tmp/avito-bracketed-choices')
CACHE = WORK / 'native-cache'
INVENTORY = Path('/tmp/avito-prospective-choices/inventory.json')
PRIOR = Path('/tmp/avito-coverage-delta-data/priors/item_priors.parquet')
PRIOR_SHARDS = (0, 32, 129, 174, 277, 280, 387, 450)
ROLES = ('p', 'q', 'r', 'out')
RAW_FIELDS = ['feed_id','timestamp','user_id','pos','item_id','category_id','item_id__embedding_idx',
              'user_embedding',*[f'f{i}' for i in range(1,6)],'history__item_id','history__item_id__embedding_idx',
              'history__category_id','history__event_type','history__event_source']


def inputs():
    paths = {int(name.split('-')[1]): Path(path) for name,path in json.loads(INVENTORY.read_text()).items()}
    assert sorted(paths) == list(range(512))
    roster = pl.read_parquet(WORK/'triples.parquet').sort('feed_id')
    assert roster['feed_id'].n_unique() == len(roster)
    return paths,roster


def groups():
    ordinary = [i for i in range(512) if i not in PRIOR_SHARDS]
    return [(ordinary[i:i+12], None) for i in range(0,len(ordinary),12)] + [([i],i) for i in PRIOR_SHARDS]


def verify_cache():
    from experiments.neural_fulltrain_20261117.compare import digest
    CACHE.mkdir(parents=True,exist_ok=True)
    root = HERE.parents[3]
    inputs = [WORK/'triples.parquet', INVENTORY, PRIOR, root/'solution/history-neural-fulltrain-r02/seed-42/model.pt',
              root/'features.py',root/'neural_data.py',root/'neural_model.py']
    spec = {str(p):digest(p) for p in inputs}
    manifest = CACHE/'sources.json'
    if manifest.exists():
        if json.loads(manifest.read_text())!=spec:
            raise ValueError('Native input fingerprint changed; provide a fresh cache directory')
    else:
        with tempfile.NamedTemporaryFile(mode='w',dir=CACHE,delete=False) as file:
            file.write(json.dumps(spec,indent=2)+'\n')
        Path(file.name).replace(manifest)


def prepare():
    verify_cache()
    paths,roster = inputs()
    ids = roster['feed_id'].implode()
    vec = embeddings(RAW_TRAIN)
    begun = time.monotonic()
    for block,(source,fold) in enumerate(groups()):
        rawfile = CACHE/f'raw-{block:02d}.parquet'
        numericfile = CACHE/f'numeric-{block:02d}.parquet'
        if numericfile.is_file():
            continue
        if not rawfile.is_file():
            raw = pl.scan_parquet([paths[i] for i in source]).select(RAW_FIELDS).filter(pl.col('feed_id').is_in(ids)).collect()
            assert raw['feed_id'].n_unique()==len(raw)
            tmp = rawfile.with_suffix('.partial')
            raw.write_parquet(tmp,compression='lz4');tmp.replace(rawfile)
        numeric = candidate_features(rawfile,vec)
        tmp = numericfile.with_suffix('.partial')
        numeric.write_parquet(tmp,compression='lz4');tmp.replace(numericfile)
        if block % 5 == 0:print('prepared block',block,len(numeric),round(time.monotonic()-begun,1),flush=True)


def read_block(rawfile,numeric,prior,state):
    from neural_data import FeedData
    keys=numeric['item_id'].unique()
    prior=prior.filter(pl.col('item_id').is_in(keys.implode()))
    d=FeedData(RAW_TRAIN,history_limit=256,features=numeric,prior_table=prior,feature_names=state['feature_names'],files=[rawfile])
    d.set_normalization(state['normalization'])
    return d


def score(data,model,roster,device,batch_limit=16):
    import torch
    from neural_data import collate_feeds
    fids=roster['feed_id'].to_numpy()
    req=roster.select([f'{r}_item_id' for r in ROLES]).to_numpy()
    expected=np.searchsorted(fids,data.feeds['feed_id'].to_numpy())
    assert np.array_equal(fids[expected],data.feeds['feed_id'].to_numpy())
    n=np.diff(data.offsets); h=np.diff(data.history_offsets)
    order=np.lexsort((n,h//32))
    out=np.full((len(data),4),np.nan,np.float32)
    candidates=data.keys['item_id'].to_numpy()
    with torch.inference_mode():
        for off in range(0,len(order),batch_limit):
            chunk=order[off:off+batch_limit]
            batch=collate_feeds([data[int(i)] for i in chunk])
            inputs={k:v.to(device) for k,v in batch.items() if k not in ('target','position')}
            logits=model(inputs).float().cpu().numpy()
            for b,i in enumerate(chunk):
                items=candidates[data.offsets[i]:data.offsets[i+1]]
                found=items[:,None]==req[expected[i]][None,:]
                assert (found.sum(0)==1).all()
                out[i]=logits[b,np.argmax(found,axis=0)]
    assert np.isfinite(out).all()
    return expected,out


def prior_for(fold,paths,default,cache):
    if fold is None:return default
    disk=CACHE/f'prior-except-{fold}.parquet'
    if disk.is_file():return pl.read_parquet(disk)
    rest=[paths[i] for i in PRIOR_SHARDS if i!=fold]
    assert len(rest)==7
    prior=priors_from_impressions(pl.scan_parquet(rest))
    if cache:
        temp=disk.with_suffix('.partial')
        prior.write_parquet(temp,compression='lz4');temp.replace(disk)
    return prior


def compare_reference(check,roster,outputs,paths,default,state,model,device):
    rng=np.random.default_rng(260911)
    sample_np=rng.choice(len(roster),size=check,replace=False)
    selected=roster[sample_np]
    chosen=selected['feed_id'].implode()
    vec=embeddings(RAW_TRAIN)
    comparison=[]
    # Independent fresh extraction from raw source, batch size one, no staged features.
    for source,fold in groups():
        raw=pl.scan_parquet([paths[i] for i in source]).select(RAW_FIELDS).filter(pl.col('feed_id').is_in(chosen)).collect()
        if raw.is_empty():continue
        with tempfile.TemporaryDirectory(dir=CACHE,prefix='independent-') as td:
            f=Path(td)/'raw.parquet'
            raw.write_parquet(f,compression='lz4')
            feature=candidate_features(f,vec)
            data=read_block(f,feature,prior_for(fold,paths,default,cache=False),state)
            ids,actual=score(data,model,roster,device,batch_limit=1)
            comparison.extend((roster['feed_id'][int(i)],np.asarray(s-outputs[i],dtype=float).tolist()) for i,s in zip(ids,actual,strict=True))
    assert len(comparison)==check
    delta=np.abs(np.asarray([x[1] for x in comparison]))
    assert delta.max()<1e-4
    return {'seed':260911,'feeds':len(comparison),'logits':int(delta.size),'max_abs_error':float(delta.max()),'mean_abs_error':float(delta.mean()),'checked_feed_ids':[x[0] for x in comparison]}


def run(device):
    verify_cache()
    import torch
    from experiments.target_039.position_permutation.refit.train import load_state,model_from,set_libraries
    from experiments.neural_fulltrain_20261117.compare import digest
    set_libraries(device)
    state=load_state(42);model=model_from(state,device).eval()
    paths,roster=inputs()
    default=pl.read_parquet(PRIOR)
    target=np.full((len(roster),4),np.nan,'f4')
    totals=0
    started=time.monotonic()
    for block,(source,fold) in enumerate(groups()):
        cached=CACHE/f'pred-{block:02d}.npz'
        if cached.exists():
            with np.load(cached) as z:
                target[z['rows']]=z['logits'];totals+=int(z['candidates'])
            continue
        feature=CACHE/f'numeric-{block:02d}.parquet'
        wait_start=time.monotonic()
        while not feature.is_file():
            if time.monotonic()-wait_start>1500:raise RuntimeError(f'Missing staged file {feature}')
            time.sleep(2)
        numeric=pl.read_parquet(feature)
        data=read_block(CACHE/f'raw-{block:02d}.parquet',numeric,prior_for(fold,paths,default,cache=True),state)
        rows,logits=score(data,model,roster,device)
        assert np.isnan(target[rows]).all()
        target[rows]=logits;totals+=len(numeric)
        np.savez(cached,rows=rows,logits=logits,candidates=len(numeric))
        if block%5==0:print('scored',block,int(np.isfinite(target[:,0]).sum()),round(time.monotonic()-started,1),flush=True)
    assert np.isfinite(target).all() and totals==roster['size'].sum()
    reference=compare_reference(20,roster,target,paths,default,state,model,device)
    dest=WORK/'r02-source.npz';tmp=WORK/'r02-source.partial.npz'
    np.savez(tmp,feed=roster['feed_id'].to_numpy(),logits=target);tmp.replace(dest)
    report={'model':'r02 seed 42','feed_count':len(roster),'full_candidate_rows':totals,
        'fields':['p','q','r','out'],'precision':'float32, TF32 off','device':device,'prior_held_out_own_shards':list(PRIOR_SHARDS),
        'history_limit':256,'source_targets_in_model_inputs':False,'source_positions_in_model_inputs':False,
        'independent_reference':reference,'source_sha256':digest(WORK/'triples.parquet'),'output_sha256':digest(dest),
        'device_name':torch.cuda.get_device_name(0) if device=='cuda' else 'cpu','seconds':round(time.monotonic()-started,1)}
    (HERE/'native-audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


def diagnostics():
    from ..organic_choices.data import CUT
    table=pl.read_parquet(WORK/'triples.parquet').sort('feed_id')
    with np.load(WORK/'r02-source.npz') as z:
        np.testing.assert_array_equal(z['feed'],table['feed_id'].to_numpy())
        v=z['logits']
    rows={}
    for label,time in [('train',table['timestamp'].to_numpy()<CUT),('held',table['timestamp'].to_numpy()>=CUT)]:
        for name,gate in [('all',np.ones(len(table),bool)),('deeper_witness',table['last_positive'].to_numpy()>table['r_pos'].to_numpy()),
                          ('same_internal_f2',table['f2_group'].to_numpy())]:
            p,q,r,out=v[time&gate].T
            rows[f'{label}_{name}']={'feeds':len(p),'bracket':{},'ordinary':{}}
            for arm,z in [('bracket',q),('ordinary',out)]:
                rows[f'{label}_{name}'][arm]={
                    'negative_above_centered_positives':int((z>0.5*(p+r)).sum()),
                    'negative_above_both_positives':int((z>np.maximum(p,r)).sum()),
                    'pairwise_accuracy':float(0.5*((p>z).mean()+(r>z).mean()))}
    report=HERE/'native-audit.json'
    data=json.loads(report.read_text())
    data['errors_by_selection']=rows
    report.write_text(json.dumps(data,indent=2)+'\n')
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['prepare','score','diagnostics'])
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    args=p.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='score':
        run(args.device)
        diagnostics()
    else:diagnostics()

"""Replay the two archived basket and two matched-audience validation experts before scoring test."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import polars as pl

from ..basket_regression import data as basket_data, fit as basket
from ..conditional_audience import fit as audience
from ..exact_covisits.recent.evaluate import arrays
from experiments.target_039.learner.fit import TEMPLATE

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-cross-source-stack')
KEYS=['feed_id','item_id']
COLS=['basket_organic','basket_choice','audience_content','audience_id']


def digest(path):
    with Path(path).open('rb') as handle: return hashlib.file_digest(handle,'sha256').hexdigest()


def save_json(path,record):
    tmp=path.with_suffix('.partial.json');tmp.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def save_parquet(path,frame):
    tmp=path.with_suffix('.partial.parquet');frame.write_parquet(tmp,compression='zstd');tmp.replace(path)


def keys(split):
    base=arrays(split)[0]
    assert not base.select(KEYS).is_duplicated().any()
    if split=='test':
        official=pl.read_parquet(TEMPLATE,columns=KEYS).sort(KEYS)
        assert official.cast(base.schema).equals(base) and len(base)==2_904_806
    return base


def discrepancy(actual,expected,tol):
    assert actual.shape==expected.shape and np.isfinite(actual).all() and np.isfinite(expected).all()
    err=abs(actual.astype('f8')-expected.astype('f8'));rmse=float(np.sqrt((err*err).mean()));maximum=float(err.max())
    assert maximum<=tol,(maximum,tol)
    return dict(rows=len(err),max_absolute=maximum,rmse=rmse,bitwise_equal_rows=int((actual==expected).sum()),correlation=float(np.corrcoef(actual,expected)[0,1]))


def baskets():
    encoded_test=basket_data.WORK/'test.npz'
    if not encoded_test.exists():basket_data.main('test')
    rec={};cache={};basekeys={split:keys(split) for split in ('val','test')}
    for split in ('val','test'):
        with np.load(basket_data.SOURCES[split]) as original, np.load(basket_data.WORK/(split+'.npz')) as encoded:
            start=original['offset'];feed=np.repeat(original['feed'],np.diff(start));items=original['item'];k=basekeys[split]
            np.testing.assert_array_equal(k['feed_id'],feed);np.testing.assert_array_equal(k['item_id'],items)
            cache[split]=(encoded['history'],encoded['offers'],np.repeat(np.arange(len(start)-1),np.diff(start)))
    test={}
    for kind in ('organic','choice'):
        model=basket_data.WORK/(kind+'-model.npz');ref=basket_data.WORK/(kind+'-val.npz')
        with np.load(model) as z, np.load(ref) as old,patch.object(basket,'METHODS',('full',)):
            values=basket.scores(z,*cache['val'])['full'];delta=discrepancy(values,old['full'],4e-5)
            test['basket_'+kind]=basket.scores(z,*cache['test'])['full'];assert np.isfinite(test['basket_'+kind]).all()
        rec[kind]=dict(model_sha256=digest(model),validation_reference_sha256=digest(ref),comparison=delta)
        print('basket',kind,delta,flush=True)
    frame=basekeys['test'].with_columns([pl.Series(k,v) for k,v in test.items()]); save_parquet(WORK/'history-basket-temp.parquet',frame)
    save_json(WORK/'history-basket-audit.json',dict(validation=rec,test_split_codes_sha256=digest(encoded_test),test_inputs_sha256=digest(basket_data.SOURCES['test'])))


def matched_audience():
    pairs=pl.read_parquet(audience.WORK/'pairs.parquet');roster=pl.read_parquet(audience.WORK/'roster.parquet');users=np.load(audience.WORK/'buyers.npy',mmap_mode='r');table=audience.embeddings(audience.RAW_TRAIN)
    assert len(pairs)==350966 and pairs['positive_t'].max()<=roster['timestamp'].max()<1790024448
    models=audience.train_period(pairs,roster,users,table,np.ones(len(pairs),bool))
    ref=audience.WORK/'recent-val.parquet';expected=pl.read_parquet(ref);valkeys=keys('val');testkeys=keys('test')
    rec={};
    with TemporaryDirectory(dir=WORK) as temp:
        validation=audience.infer(audience.VAL,models,Path(temp)/'validation.parquet')
        assert expected.select(KEYS).cast(valkeys.schema).equals(valkeys) and validation.select(KEYS).cast(valkeys.schema).equals(valkeys)
        for c in ('real_content','real_id'):
            rec[c]=discrepancy(validation[c].to_numpy(),expected[c].to_numpy(),4e-5);print('audience',c,rec[c],flush=True)
        test=audience.infer(audience.TEST,models,Path(temp)/'test.parquet')
        assert test.select(KEYS).cast(testkeys.schema).equals(testkeys)
        output=testkeys.with_columns(test['real_content'].alias('audience_content'),test['real_id'].alias('audience_id'))
        assert np.isfinite(output.select('audience_content','audience_id').to_numpy()).all()
        save_parquet(WORK/'history-audience-temp.parquet',output)
    real,mem=models['real'];save_json(WORK/'history-audience-audit.json',dict(source_pairs=len(pairs),source_pair_sha256=digest(audience.WORK/'pairs.parquet'),source_roster_sha256=digest(audience.WORK/'roster.parquet'),source_last_timestamp=int(roster['timestamp'].max()),real_weight_sha256=hashlib.sha256(real.tobytes()).hexdigest(),memory_items=len(mem[0]),validation_reference_sha256=digest(ref),validation=rec))


def basket_provenance():
    chunks={k:[] for k in ('uid','feed','timestamp','eligible')}
    for name in ('old','new'):
        with np.load(basket_data.SOURCES[name]) as source,np.load(basket_data.WORK/(name+'.npz')) as codes:
            for k in ('uid','feed','timestamp'):chunks[k].append(source[k])
            h=codes['history'];chunks['eligible'].append((h[:,:4]>=0).any(1)&(h[:,4:]>=0).any(1))
    u,f,t,eligible=[np.concatenate(chunks[k]) for k in chunks]
    ix=np.flatnonzero(u>0);order=ix[np.lexsort((f[ix],t[ix],u[ix]))]
    first=order[np.r_[True,np.diff(u[order])!=0]]
    q=np.quantile(t[first],[.12,.83]).astype('i8');fit=first[(t[first]>q[0])&(t[first]<=q[1])]
    result={'choice_fit_buyers':len(fit),'organic_fit_buyers':int(eligible[fit].sum()),'latest_source_fit_time':int(t[fit].max()),
            'expert_inputs':'source-global SID coefficient matrix and released prior history; no per-user parameter or ID lookup'}
    for split in ('val','test'):
        with np.load(basket_data.SOURCES[split]) as z:
            official=np.unique(z['uid']);official=official[official>0];first_time=int(z['timestamp'].min())
        assert result['latest_source_fit_time']<first_time
        result[split]=dict(known_buyers=len(official),earliest_official_time=first_time,
                           seen_in_choice_fit=len(np.intersect1d(official,u[fit])),
                           seen_in_organic_fit=len(np.intersect1d(official,u[fit][eligible[fit]])))
    return result


def merge():
    key=keys('test');a=pl.read_parquet(WORK/'history-basket-temp.parquet');b=pl.read_parquet(WORK/'history-audience-temp.parquet')
    assert a.select(KEYS).cast(key.schema).equals(key) and b.select(KEYS).cast(key.schema).equals(key)
    out=key.with_columns(*[a[k] for k in COLS[:2]],*[b[k] for k in COLS[2:]])
    for k in COLS:assert out[k].dtype==pl.Float32 and out[k].null_count()==0 and out[k].is_finite().all()
    path=WORK/'history-test.parquet';save_parquet(path,out); replay=pl.read_parquet(path);assert replay.equals(out)
    receipt=dict(canonical_order='feed_id,item_id ascending; verified against sorted official template and archived witness keys',rows=len(out),feeds=out['feed_id'].n_unique(),columns=COLS,test_keys_equal=True,roundtrip_equal=True,output=str(path),sha256=digest(path),
                 basket=json.loads((WORK/'history-basket-audit.json').read_text()),audience=json.loads((WORK/'history-audience-audit.json').read_text()),test_statistics={k:{'min':out[k].min(),'max':out[k].max(),'mean':out[k].mean(),'nonzero':int((out[k]!=0).sum())} for k in COLS})
    receipt['basket']['source_buyer_overlap']=basket_provenance()
    save_json(HERE/'history-test.json',receipt);print('READY',len(out),receipt['sha256'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('basket','audience','merge','all'),default='all',nargs='?');args=parser.parse_args();WORK.mkdir(exist_ok=True)
    if args.stage in ('all','basket'):baskets()
    if args.stage in ('all','audience'):matched_audience()
    if args.stage in ('all','merge'):merge()

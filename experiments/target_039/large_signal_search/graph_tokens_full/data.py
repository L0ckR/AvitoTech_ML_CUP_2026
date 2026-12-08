from pathlib import Path
import hashlib

import numpy as np
import polars as pl
import torch
from torch.nn.utils.rnn import pad_sequence

from ..r02_tuning.run import setup,prepare_batch,ANCHOR,R02,FIT_END,TUNE_END,KEY,write
from ..organic_choices.evaluate import baselines
from ..exact_covisits.recent.evaluate import arrays
from ..backbone_transfer_v2.oracle import permuted_groups
from ..choice_expert.evaluate import components

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-graph-tokens-full')

def digest(v):
    return hashlib.sha256(v).hexdigest()

def feature_table(z,split,choice):
    k,old,new=arrays(split)
    assert k.cast(z['raw'].select(KEY).schema).equals(z['raw'].select(KEY))
    f,i=z['feed'],z['it'];st,n=components(f)
    actual=old.astype('i8')+2*new.astype('i8')
    null=permuted_groups(actual,choice,f,i,st,n)
    group={}
    for name,x in [('real',actual),('shuffled',null),('zero',np.zeros_like(actual))]:
        native=np.zeros(len(x),'i8')
        native[z['src']]=x
        np.testing.assert_array_equal(native[z['src']],x)
        group[name]=torch.from_numpy(native)
    return group,actual,dict(rows=len(actual),changed=int((null!=actual).sum()),real_counts=np.bincount(actual,minlength=4).tolist(),
                             key_order=digest(z['src'].astype('<i8').tobytes()))

def val():
    z=setup()
    raw,_,_,models,_=baselines()
    assert z['raw'].equals(raw)
    group,actual,info=feature_table(z,'val',models['choice_release'])
    z.update(group=group,actual=actual)
    z['archives']={}
    held=z['tt']>FIT_END
    for seed in [42,666]:
        r=pl.read_parquet(R02/f'seed-{seed}/validation_predictions.parquet').sort(KEY)
        expected=z['raw'].filter(pl.Series(held)).select(*KEY,'target')
        assert r.select(*KEY,'target').cast(expected.schema).equals(expected)
        p=np.full(len(held),np.nan,'f4');p[held]=r['score'].to_numpy();z['archives'][seed]=p
    write(HERE/'input-val.json',info)
    return z

def batch(z,indices,arm,device):
    b,_=prepare_batch(z,indices,False)
    d=z['data'];m=z['group'][arm]
    flags=pad_sequence([m[d.offsets[i]:d.offsets[i+1]] for i in indices],batch_first=True)
    assert flags.shape==b['candidate_padding'].shape
    return {k:v.to(device) for k,v in {**b,'graph_group':flags}.items()}

def cache(z,seed):
    if seed==666:return z['teacher']
    r=pl.read_parquet('/tmp/avito-cross-seed-latents-039/seed42-keys.parquet')
    assert r.select(KEY).cast(z['data'].keys.schema).equals(z['data'].keys)
    return r['raw'].to_numpy()

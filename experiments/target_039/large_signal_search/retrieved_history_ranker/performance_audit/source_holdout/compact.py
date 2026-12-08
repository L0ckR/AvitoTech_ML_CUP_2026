"""Bind complete earlier train slates to unlabelled model inputs, preserving native candidate coordinates."""
from dataclasses import fields
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace
import json
import os

import numpy as np
import torch

from ... import history, train, evaluate as ev, inputs
from ...collab_input import adapter
from ...population import features
from ...train_collab import export as donor
from ...v9_stream import data as v9data
from ....sequential_transducer.batches import GPUBlock

HERE=Path(__file__).resolve().parent
WORK=train.WORK/'source-holdout'
COMPACT=WORK/'compact.npz'
TRUTH=WORK/'truth.npz'
ROSTER=WORK/'roster.npz'
RECEIPT=HERE/'compact.json'
FEED=('feed','uid','timestamp','size','hlen','user')
CAND=('idx','iid','cat','x','rank2')
HIST=('hidx','hcat','htype','hsource')


def save(path, values):
    with NamedTemporaryFile(dir=path.parent,suffix='.partial',delete=False) as handle:
        tmp=Path(handle.name)
        np.savez(handle,**values)
    try:
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


class Shard(SimpleNamespace):
    def __len__(self):
        return len(self.feed)


def read():
    with np.load(COMPACT,allow_pickle=False) as src:
        d=dict(src)
    graph=d.pop('graph10')
    n=len(d['iid'])
    # The production Batch API accepts target/position arrays; expose only neutral placeholders.
    d.update(split='train',part=0,pos=np.full(n,-1,'i2'),target=np.zeros(n,'i1'),pos_cell=np.zeros(n,'u2'))
    return Shard(**d),graph


def prepared():
    sh,graph10=read()
    block,lut=history.compact_block(sh,train.vectors('train'),'cpu')
    return sh,block,lut,graph10


def convert(block,graph10):
    # CollabInput's standard constructor binds a full physical shard. Observations were already joined
    # at exact native candidate addresses; reuse its ordinary batch and augmentation after this binding.
    source=adapter.CollabInput.__new__(adapter.CollabInput)
    source.block=block
    source.values=torch.from_numpy(graph10)
    return source.convert


def verify(sh, block, lut, graph10, picked, part, local):
    ids=np.array([picked])
    actual=convert(block,graph10)(ids,lut)
    native,blk,bank=train.prepare('train',int(part),train.vectors('train'),'cpu')
    expected=adapter.CollabInput(blk).convert(np.array([local]),bank)
    if sh.feed[picked]!=native.feed[local] or sh.size[picked]!=native.size[local]:
        raise ValueError('Mismatch at parity keys')
    checked=[]
    for field in fields(expected):
        n=field.name
        if n in ('target','position','domain_mix','candidate_row','feed_index'):
            continue
        a,b=getattr(expected,n),getattr(actual,n)
        if a is None or b is None:
            if a is not b: raise ValueError(f'Missing {n}')
        else:
            torch.testing.assert_close(a,b,atol=0,rtol=0,msg=f'Native mismatch: {n}')
        checked.append(n)
    return dict(feed=int(sh.feed[picked]),part=int(part),local=int(local),exact_tensor_fields=checked,
                native_feature_count=int(actual.inputs.shape[-1]))


def build():
    WORK.mkdir(exist_ok=True,parents=True)
    with np.load(ROSTER,allow_pickle=False) as a: r=dict(a)
    if RECEIPT.exists():
        card=json.loads(RECEIPT.read_text())
        if (card['compact_sha']==ev.sha(COMPACT) and card['truth_sha']==ev.sha(TRUTH)
            and card['roster_sha']==ev.sha(ROSTER)):
            return
        raise ValueError('Existing compact holdout no longer matches roster or scores')
    rows={k:[] for k in (*FEED,*CAND,*HIST,'graph10')}
    labels=[]
    coverage=dict(cached_parts=0,fresh_parts=0,cached_rows=0,recomputed_rows=0)
    native_file=[]
    for part in np.unique(r['part']):
        subset=np.flatnonzero(r['part']==part)
        ids=r['local'][subset]
        src=train.load_shard('train',int(part))
        if not np.array_equal(src.feed[ids],r['feed_id'][subset]):
            raise ValueError('Native feed roster alignment failure')
        for k in (*FEED,*HIST):
            rows[k].append(getattr(src,k)[ids])
        candidates=np.concatenate([np.arange(src.offset[i],src.offset[i+1],dtype='i4') for i in ids])
        for k in CAND:
            rows[k].append(getattr(src,k)[candidates])
        labels.append(src.target[candidates])
        cache=features.cache_path('train',part)
        if cache.exists():
            a=np.load(cache,mmap_mode='r',allow_pickle=False)
            if a.shape!=(len(src.iid),features.DIM) or a.dtype!=np.float16:
                raise ValueError('Invalid original graph archive')
            g=a[candidates]
            if not native_file:
                compare_active=features.compute('train',int(part),ids).astype('f2')
                np.testing.assert_array_equal(g,compare_active)
                native_file=[int(subset[0]),int(part),int(ids[0])]
            coverage['cached_parts']+=1
            coverage['cached_rows']+=len(g)
        else:
            g=features.compute('train',int(part),ids).astype('f2')
            coverage['fresh_parts']+=1
            coverage['recomputed_rows']+=len(g)
        if not np.isfinite(g).all():raise ValueError('Nonfinite archived graph')
        rows['graph10'].append(g)
        if (int(part)+1)%64==0: print('packed native shards',part+1,flush=True)
    d={k:np.concatenate(v) for k,v in rows.items()}
    d['offset']=np.r_[0,np.cumsum(d['size'],dtype='i8')]
    y=np.concatenate(labels)
    if (not np.array_equal(d['feed'],r['feed_id']) or not np.array_equal(d['size'],r['size'])
        or not np.array_equal(np.add.reduceat(y,d['offset'][:-1]),r['positives'])
        or not np.isin(y,[0,1]).all()):
        raise ValueError('Training targets/roster mismatch')
    save(COMPACT,d)
    save(TRUTH,dict(f=np.repeat(d['feed'],d['size']),i=d['iid'],y=y,off=d['offset']))
    if not native_file:
        raise ValueError('No native calibration shard available for parity')
    sh,block,lut,graph10=prepared()
    parity=verify(sh,block,lut,graph10,*native_file)
    card=dict(feeds=len(sh),candidates=len(y),compact_sha=ev.sha(COMPACT),truth_sha=ev.sha(TRUTH),
              roster_sha=ev.sha(ROSTER),compact_bytes=COMPACT.stat().st_size,graph_columns=list(features.NAMES),
              graph_archives={k:ev.sha(features.WORK/f'{k}.json') for k in ('history','shown')},
              coverage=coverage,parity=parity,labels_in_compact=False,model_position_suppressed=True)
    ev.write_report(RECEIPT,card)
    print('compact ready',len(sh),len(y),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    build()

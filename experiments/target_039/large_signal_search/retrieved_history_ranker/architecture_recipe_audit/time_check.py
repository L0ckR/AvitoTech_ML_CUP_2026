"""Verify how the fixed buyer-disjoint pilot overlaps in time with source evaluation."""
import json
import numpy as np
import torch

from .. import evaluate as ev, train
from ..performance_audit.packing import bench, stage
from ..performance_audit.source_holdout import compact
from ..v9_stream import learn
from .pilot import HERE


def main():
    calendar, feeds, users = [], [], []
    rows=json.loads((bench.HERE/'stage.json').read_text())['parts']
    for row in rows:
        part=row['part']
        path=stage.WORK/f'random-{part:03d}.pt'
        if ev.sha(path)!=row['samples']['random']['native_sha']:
            raise ValueError('Unexpected panel shard')
        keys=torch.load(path,map_location='cpu',weights_only=True,mmap=True)['keys']
        sh=train.Shard('train',part)
        local=keys['local_feed'].numpy()
        np.testing.assert_array_equal(sh.feed[local],keys['feed'].numpy())
        calendar.extend(sh.timestamp[local])
        users.extend(sh.uid[local])
        feeds.extend(sh.feed[local])
    with np.load(compact.ROSTER) as a:r=dict(a)
    primary=np.flatnonzero(r['primary'])
    other=np.random.default_rng(113).choice(np.flatnonzero(~r['primary']),len(primary),replace=False)
    selected=np.sort(np.r_[primary,other])
    receipt=json.loads((HERE/'pilot.json').read_text())
    assert learn.digest(np.asarray(feeds))==receipt['train_feed_sha']
    assert learn.digest(r['feed_id'][selected])==receipt['eval_feed_sha']
    assert not np.intersect1d(users,r['user_id']).size
    assert not np.intersect1d(feeds,r['feed_id']).size
    assert (r['timestamp']<r['first_val_timestamp']).all()
    times=np.sort(calendar)
    info={}
    for key,ids in [('primary',primary),('other',other),('combined',selected)]:
        later=len(times)-np.searchsorted(times,r['timestamp'][ids],side='right')
        info[key]=dict(feeds=len(ids),unique_buyers=len(np.unique(r['user_id'][ids])),
                       eval_with_future_train=int((later>0).sum()),median_later_train_feeds=float(np.median(later)),
                       eval_strictly_after_all_train=int((r['timestamp'][ids]>times[-1]).sum()))
    ev.write_report(HERE/'time.json',dict(train_min=int(times[0]),train_max=int(times[-1]),
                    train_feed_sha=receipt['train_feed_sha'],eval_feed_sha=receipt['eval_feed_sha'],
                    buyer_overlap=0,feed_overlap=0,slices=info))


if __name__=='__main__': main()

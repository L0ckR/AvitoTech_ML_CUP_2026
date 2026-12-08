"""Describe residual geometry, user separation and other observed actions on matched pilot rosters."""
import numpy as np

from .. import data as native
from .stage import HERE, WORK, TAGS
from ...sequential_transducer.data import ROOT


def stats(x):
    return dict(mean=float(x.mean()),quantiles=np.quantile(x,[0,.25,.5,.75,.9,1]).tolist())


def main():
    arr=lambda k:native.arr(WORK,k)
    ids=arr('uid')
    forbidden=np.unique(np.concatenate([np.load(p,mmap_mode='r') for split in ['val','test'] for p in (ROOT/split).glob('*/uid.npy')]))
    assert np.all(ids>0) and len(np.unique(ids))==len(ids) and not np.isin(ids,forbidden[forbidden>0]).any()
    pos=arr('pos');ti=arr('time');off=arr('off');labels=arr('label');item=arr('iid')
    nonedge_pos=((pos>0)&(pos<np.repeat(np.maximum.reduceat(pos,off[:-1]),np.diff(off))))
    end=np.repeat(np.maximum.reduceat(pos,off[:-1]),np.diff(off))
    nonedge_pos &= ((end>=30)|(pos!=end-2))&(labels>0)
    counts=np.add.reduceat(nonedge_pos.astype('i4'),off[:-1]);observed={}
    for t in TAGS:
        src=np.load(WORK/(t+'.npz')); g=src['gids'];roster=src['roster'];p=src['positions']
        assert np.array_equal(ids[g],roster[:,4:])
        others=np.empty(g.shape,'i4');after=others.copy()
        for n,rr in enumerate(roster):
            for buyer,j in enumerate(g[n]):
                rows=slice(off[j],off[j+1]);ok=nonedge_pos[rows]&(item[rows]!=rr[0])&(item[rows]!=rr[1])
                others[n,buyer]=ok.sum();after[n,buyer]=(ok&(pos[rows]>p[n,buyer].max())).sum()
        mem=(after>0).sum(1)
        assert np.all(mem==2) if 'reached' in t else np.all(mem!=2)
        observed[t]=dict(early_time_range=[int(ti[g].min()),int(ti[g].max())],
            nonedge_positives_per_feed=stats(counts[g]),nonedge_positives_outside_exact_pair_per_feed=stats(others),
            fraction_at_least_one_other_nonedge_positive_both_buyers=float((others.min(1)>0).mean()),
            reached_buyers_count=np.bincount(mem,minlength=3).tolist())
    result=dict(known_official_buyers=int((forbidden>0).sum()),overlapping_official_buyers=0,
                source_unique_buyers=len(ids),source_arms_buyer_overlap=0,
                source_checkpoint_trained_on_production_labels=True,groups=observed)
    native.save_json(HERE/'source-audit.json',result)
    print([(t,round(v['nonedge_positives_per_feed']['mean'],2),v['reached_buyers_count']) for t,v in observed.items()])


if __name__=='__main__':main()

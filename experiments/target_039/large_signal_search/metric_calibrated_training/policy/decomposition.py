"""Label-free factorial replay: swap score histograms and orderings within each slate."""
import json

import numpy as np

from .method import HERE, SEEDS, WORK, getlib, policy, save, segment_indices
from .evaluate import scores
from ...target_guided_updates.evaluate import assess


def replace_histogram(feed,item,original,histogram):
    # Keep exactly the requested weak ordering, including every original tie.
    order=np.lexsort((item,original,feed))
    values=histogram[np.lexsort((item,histogram,feed))].astype('f8')
    ordered=original[order]
    ff=feed[order]
    start=np.r_[0,np.flatnonzero((ordered[1:]!=ordered[:-1])|(ff[1:]!=ff[:-1]))+1]
    n=np.diff(np.r_[start,len(order)])
    rep=np.add.reduceat(values,start)/n
    group=ff[start]
    for j in np.flatnonzero((group[1:]==group[:-1])&(rep[1:]<=rep[:-1]))+1:
        while j<len(rep) and group[j]==group[j-1] and rep[j]<=rep[j-1]:
            rep[j]=np.nextafter(rep[j-1],np.inf);j+=1
    assert np.all((rep[1:]>rep[:-1])|(group[1:]!=group[:-1]))
    out=np.empty_like(values);out[order]=np.repeat(rep,n);return out


def main():
    with np.load(WORK/'data.npz') as archive:d={k:archive[k] for k in archive.files}
    metrics=json.loads((HERE/'metrics.json').read_text());lib=getlib();out={}
    for j,(factor,trial) in enumerate(metrics['temps'].items()):
        tau=trial['tau']
        alpha=trial['arms']['pl']['alpha']
        delta=np.mean([np.load(WORK/f'pl-t{j}-{s}.npy').astype('f8') for s in SEEDS],axis=0)
        ww={}
        for name in ('cal','early','late'):
            groups=np.flatnonzero(d[name]);rows,offset=segment_indices(d['off'],groups)
            f,i,y,b=(d[k][rows] for k in ('f','i','y','b'));ids=f[offset[:-1]]
            learned=scores(b,delta[rows],alpha)
            shape=replace_histogram(f,i,b,learned);rank=replace_histogram(f,i,learned,b)
            for a,c in [(shape,b),(rank,learned)]:
                np.testing.assert_array_equal(assess(a,f,i,y)['rank'],assess(c,f,i,y)['rank'])
            tr=trial['waves'][name]
            diffs=[]
            for seed in range(4):
                s,_=policy(lib,shape,y,offset,ids,tau,702119+seed,16)
                r,_=policy(lib,rank,y,offset,ids,tau,702119+seed,16)
                diffs.append([s.mean(),r.mean()])
            shape_gain,order_gain=np.mean(diffs,0)-tr['expected_base']
            total=tr['expected_policy']['pl']['improvement']
            ww[name]=dict(learned_expected_gain=total,only_histogram_gain=float(shape_gain),
                only_order_gain=float(order_gain),interaction=float(total-shape_gain-order_gain),
                order_only_actual_delta=tr['arms']['pl']['delta'],histogram_only_actual_delta=0.)
        out[factor]=dict(alpha=alpha,testing=ww)
    save('decomposition.json',out)


if __name__=='__main__':main()

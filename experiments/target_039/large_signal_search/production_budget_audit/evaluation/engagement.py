"""Transfer the contribution of realized actions, holding the exposure and audience of each item fixed."""
import argparse
import json
import numpy as np
from .score import HERE, WORK, inputs, load, map_to_archive, assess, compare, official_scorer
from ...choice_expert.evaluate import components
from ..stage import npy


def stage():
    universe=np.load(WORK/'terms.npy',mmap_mode='r')
    with np.load(WORK/'real8-counts.npz') as counts:
        old=(1+counts['targets'])/(1+counts['expected'])
        control=(1+counts['shuffled'])/(1+counts['expected'])
    for split in ('val','test'):
        folder=WORK/split
        use=np.searchsorted(universe,np.load(folder/'terms.npy'))
        matrix=np.load(folder/'real8.npy')
        np.testing.assert_array_equal(matrix[:,1],old[use].astype('f4'))
        matrix[:,1]=control[use].astype('f4')
        npy(folder/'sham8.npy',matrix)


def main():
    f,i,y,b,archive,masks=inputs()
    n=len(f)
    delta8=load('real8',n).astype('f8')-load('sham8',n)
    delta512=load('real512',n).astype('f8')-load('sham512',n)
    changes={'incremental':delta512-delta8,'all_512':delta512,'only_8':delta8}
    st,size=components(f)
    rng=np.random.default_rng(81178)
    order=np.lexsort((i,-b,f))
    batch=np.arange(n)
    for s,k in zip(st,size):
        for a in range(s,s+k,8):
            block=order[a:min(a+8,s+k)]
            batch[block]=rng.permutation(block)
    changes['incremental_shuffled']=changes['incremental'][batch]
    moved={}
    for name,amount in changes.items():
        corrected=(archive.astype('f8')+amount).astype('f4')
        moved[name]=(map_to_archive(corrected,archive,f,i).astype('f8')-archive)/3.
    weights=(0,.5,1.,3.)
    c=masks['cal']
    cal={w:float(assess((b[c].astype('f8')+w*moved['incremental'][c]).astype('f4'),f[c],i[c],y[c])['ndcg'].mean()) for w in weights}
    alpha=max(weights,key=cal.get)
    result={}
    judge=official_scorer()
    for wave,m in masks.items():
        ff,ii,yy,base=f[m],i[m],y[m],b[m]
        baseline=assess(base,ff,ii,yy,judge)
        rows={}
        for key,dose in [('fixed',1.),('selected',alpha)]:
            pred={arm:assess((base.astype('f8')+dose*v[m]).astype('f4'),ff,ii,yy,judge) for arm,v in moved.items()}
            rows[key]={arm:compare(p,baseline,yy) for arm,p in pred.items()}
            rows[key]['incremental_to_shuffle']=compare(pred['incremental'],pred['incremental_shuffled'],yy)
        result[wave]=rows
    (HERE/'engagement.json').write_text(json.dumps(dict(selected=alpha,calibration=cal,waves=result),indent=2)+'\n')
    print(alpha, {p:{a:round(r['delta'],7) for a,r in row['fixed'].items()} for p,row in result.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['stage','evaluate'])
    stage() if p.parse_args().action=='stage' else main()

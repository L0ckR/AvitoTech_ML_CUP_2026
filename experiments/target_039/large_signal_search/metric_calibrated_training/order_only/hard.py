"""Post-hoc matched ablation replacing archived PL discounts by exact competition discounts."""
import numpy as np

from ...target_guided_updates.evaluate import assess, compare, official_scorer
from ..policy.evaluate import scores
from .common import GRID, SEEDS, SOURCE, WORK, save, segment_indices
from .evaluate import crossing
from .fit import blocks, dictionary, train


def main():
    with np.load(SOURCE/'data.npz') as a:d={k:a[k] for k in a.files}
    z=blocks(d);features=np.load(SOURCE/'features.npy',mmap_mode='r');x=features[z['rows']]
    off=z['off'];e=z.copy();slot=np.arange(len(x))-np.repeat(off[:-1],np.diff(off))
    e['h']=1/np.log2(2.+slot)
    traces={};deltas=[]
    for seed in SEEDS:
        # Keep the exact 55 directions that all three original arms received.
        basis,names=dictionary(x,z,seed)
        coef,desc=train(e,x,basis,names,seed,0)
        traces[str(seed)]=desc
        np.save(WORK/f'coef-hard-{seed}.npy',coef)
        result=np.empty(len(features),'f4')
        for j in range(0,len(result),49152):
            sl=slice(j,j+49152);result[sl]=features[sl].astype('f8')@coef
        st=d['off'][:-1];n=np.diff(d['off'])
        out=(result.astype('f8')-np.repeat(np.add.reduceat(result.astype('f8'),st)/n,n)).astype('f4')
        np.save(WORK/f'hard-{seed}.npy',out);deltas.append(out)
    delta=np.mean(np.stack(deltas).astype('f8'),axis=0)
    cal,_=segment_indices(d['off'],np.flatnonzero(d['cal']))
    f,i,y,b=(d[k][cal] for k in ('f','i','y','b'))
    ref=assess(b,f,i,y)
    values=[float(np.mean(assess(scores(b,delta[cal],h),f,i,y)['ndcg']-ref['ndcg'])) for h in GRID]
    alpha=GRID[int(np.argmax(values))];waves={};judge=official_scorer()
    for tag in ('fit','cal','early','late'):
        ids,loc=segment_indices(d['off'],np.flatnonzero(d[tag]))
        f,i,y,b=(d[k][ids] for k in ('f','i','y','b'))
        base=assess(b,f,i,y,judge)
        waves[tag]={};ruler=1/np.log2(2.+np.arange(np.diff(loc).max()))
        zs=dict(y=y,off=loc,idcg=np.r_[0.,ruler.cumsum()][np.add.reduceat(y,loc[:-1])])
        for label,scale in [('selected',alpha),('standard',1/8)]:
            new=assess(scores(b,delta[ids],scale),f,i,y,judge)
            stats=compare(new,base,y);stats.update(crossing(zs,new,base))
            stats['ndcg']=float(new['ndcg'].mean());stats['alpha']=scale
            stats['individual_seed']={str(seed):float(np.mean(assess(scores(b,dd[ids],scale),f,i,y)['ndcg']-base['ndcg'])) for dd,seed in zip(deltas,SEEDS)}
            waves[tag][label]=stats
    save('hard.json',dict(after_external_ablation=True,same_directions=True,train=traces,cal_grid=values,alpha=alpha,waves=waves))
    print('hard',alpha,[(t,s['selected']['delta']) for t,s in waves.items()],flush=True)


if __name__=='__main__':main()

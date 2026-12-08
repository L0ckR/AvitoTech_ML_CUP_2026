"""Honest full-slate and one-revealed-positive evaluations on disjoint waves."""
import numpy as np
from .data import WORK,ARCHIVE,save
from .infer import KEYS
from ....metric_calibrated_training.policy.method import segment_indices
from ....target_guided_updates.evaluate import assess,compare,official_scorer

GRID=(0.,1/16,1/8,1/4,1/2)


def main(full=False):
    source='all-val.npz' if full else 'val.npz'
    d=dict(np.load(ARCHIVE));z=dict(np.load(WORK/source));vjudge=official_scorer()
    off=d['off'];nf=len(off)-1;f,i,b,y=(d[k] for k in ('f','i','b','y'))
    sz=np.diff(off);feed_ix=np.repeat(np.arange(nf),sz);npplus=np.add.reduceat(y,off[:-1])
    result=dict(grid=GRID,actual_public=.3727161009)
    for name in (('unknown',) if full else ('observed','unknown')):
        groups=z['valid'] if name=='observed' else np.ones(nf,bool)
        include=groups[feed_ix].copy()
        if name=='observed':include[z['seed'][groups]]=False
        cov={};store={}
        for p in ('fit','cal','early','late'):
            mask=include&d[p][feed_ix];rr=np.flatnonzero(mask)
            n=np.count_nonzero(d[p]&groups);gap=np.r_[0,1+np.flatnonzero(f[rr][1:]!=f[rr][:-1]),len(rr)]
            assert len(gap)-1==n and np.all(np.add.reduceat(y[rr],gap[:-1])>=1)
            if name=='observed':assert np.sum(npplus[d[p]&groups]-1)==y[rr].sum()
            store[p]=(rr,gap);cov[p]={'feeds':int(n),'rows':len(rr),'positive_targets':int(y[rr].sum()),
                'all_feeds':int(d[p].sum()),'multi_positive_feeds':int((d[p]&(npplus>=2)).sum()),
                'top16_first_probability_mass_mean':float(z['mass'][d[p]&groups].mean())}
        def de_mean(v,ptr):
            k=np.diff(ptr);return v.astype('f8')-np.repeat(np.add.reduceat(v.astype('f8'),ptr[:-1])/k,k)
        idx,ptr=store['fit'];szf=np.diff(ptr);w=1/(len(szf)*np.repeat(szf,szf))
        std_ref=np.sqrt(w@de_mean(b[idx],ptr)**2)
        rms=np.sqrt(w@de_mean(z[name+'_real'][idx],ptr)**2);factor=std_ref/rms
        def score(p,arm,alpha,ver=False):
            rr=store[p][0];new=(b[rr].astype('f8')+alpha*factor*z[name+'_'+arm][rr]).astype('f4')
            return assess(new,f[rr],i[rr],y[rr],vjudge if ver else None)
        refs={p:score(p,'real',0,True) for p in ('cal','early','late')}
        cal={k:[float((score('cal',k,a)['ndcg']-refs['cal']['ndcg']).mean()) for a in GRID] for k in KEYS}
        dose=GRID[int(np.argmax(cal['real']))];waves={}
        for p in ('early','late'):
            rr=store[p][0];wave={'baseline':float(refs[p]['ndcg'].mean())}
            for tag,alpha in [('selected',dose),('fixed_eighth',.125)]:
                aug={k:score(p,k,alpha,k=='real' and tag=='selected') for k in KEYS}
                wave[tag]={k:dict(ndcg=float(q['ndcg'].mean()),**compare(q,refs[p],y[rr])) for k,q in aug.items()}
                for ctl in ('real_fake','sham'):
                    wave[tag]['real_minus_'+ctl]=compare(aug['real'],aug[ctl],y[rr])
            waves[p]=wave
        result[name]=dict(coverage=cov,scale={'base':float(std_ref),'real':float(rms),'common':float(factor)},
                          chosen=dose,cal=cal,waves=waves)
        print(name,dose,[(p,waves[p]['selected']['real']['delta'],waves[p]['fixed_eighth']['real']['delta']) for p in waves],flush=True)
    save('full-ranking' if full else 'ranking',result)

if __name__=='__main__':
    import sys
    main('--full' in sys.argv)

"""Freeze calibration doses, compare the incremental value of conditional evidence, inspect metric targets."""
import numpy as np
from ..data import ARCHIVE
from .....target_guided_updates.evaluate import assess,compare,official_scorer
from .stage import WORK,ARMS,write


GRID=(0.,1/32,1/16,1/8,1/4,1/2,1.,2.)


def center(v,off):
    n=np.diff(off);return v-np.repeat(np.add.reduceat(v,off[:-1])/n,n)


def main(candidate_measure=False):
    d=np.load(ARCHIVE);off=d['off'];n=np.diff(off);g=np.repeat(np.arange(len(n)),n)
    suffix='-uniform-candidate' if candidate_measure else ''
    f,i,b,y=[d[k] for k in ('f','i','b','y')];pred=dict(np.load(WORK/('predictions'+suffix+'.npz')))
    corr={};amplitude={}
    for k in ('static',*ARMS):
        v=pred['value_'+k].astype('f8'); anchored=np.log(v)
        if k!='static': anchored-=np.log(pred['value_static'].astype('f8'))
        corr['value_'+k]=center(anchored,off)
        if candidate_measure:continue
        lr=pred['direct_'+k].astype('f8')
        corr['direct_full_'+k]=center(lr,off)
        if k!='static':corr['direct_'+k]=center(lr-pred['direct_static'].astype('f8'),off)
    const=np.linspace(-.31,.41,len(n))
    check=center(np.repeat(const,n),off)
    assert np.abs(check).max()<1e-12
    np.testing.assert_array_equal(b,(b.astype('f8')+check).astype('f4'))
    judge=official_scorer()
    sets={p:np.flatnonzero(d[p][g]) for p in ('fit','cal','early','late')}; yy={p:y[ix] for p,ix in sets.items()}
    def score(p,k=None,w=0.,ver=False):
        rr=sets[p];v=b[rr] if w==0 else (b[rr].astype('f8')+w*corr[k][rr]).astype('f4')
        return assess(v,f[rr],i[rr],yy[p],judge if ver else None)
    refs={p:score(p,ver=True) for p in ('cal','early','late')};protected=sets['fit']
    for k,arr in corr.items():
        a=arr[protected];sd=np.sqrt(np.mean(np.add.reduceat(a*a,np.r_[0,np.cumsum(n[d['fit']])[:-1]])/n[d['fit']]))
        amplitude[k]=float(sd)
    print('calibrate',flush=True)
    cal={k:[0 if a==0 else (score('cal',k,a)['ndcg']-refs['cal']['ndcg']).mean() for a in GRID] for k in corr}
    doses={k:GRID[int(np.argmax(v))] for k,v in cal.items()}
    report=dict(incumbent_public=.3727161009,amplitude=amplitude,grid=GRID,calibration_delta=cal,doses=doses,
                feed_only_centering_max_absolute=np.abs(check).max(),waves={})
    for p in ('early','late'):
        assert len(refs[p]['ndcg']) in (2069,4811)
        summary={'base':float(refs[p]['ndcg'].mean()),'feeds':len(refs[p]['ndcg']),'arms':{},'contrasts':{}}
        cache={}
        def ranking(k,a):
            if a==0:return refs[p]
            key=(k,a)
            if key not in cache:cache[key]=score(p,k,a,k=='value_real' and a==doses[k])
            return cache[key]
        for k in corr:
            family=k.removesuffix(k.split('_')[-1]);primary=family+'real'
            sr={}
            for tag,w in [('own',doses[k]),('real_weight',doses[primary]),('unit',1.)]:
                val=ranking(k,w);sr[tag]=dict(ndcg=val['ndcg'].mean(),dose=w,**compare(val,refs[p],yy[p]))
            summary['arms'][k]=sr
        for family in (('value_',) if candidate_measure else ('value_','direct_','direct_full_')):
            k=family+'real'
            for rival in ('wrong','sham',*(['static'] if family=='direct_full_' else [])):
                ka=family+rival;out={}
                for tag,a,aa in [('own',doses[k],doses[ka]),('real_weight',doses[k],doses[k]),('unit',1.,1.)]:
                    out[tag]=compare(ranking(k,a),ranking(ka,aa),yy[p])
                summary['contrasts'][k+'__'+ka]=out
        report['waves'][p]=summary
    write('official'+suffix,report)
    print('dose',doses)
    for p,v in report['waves'].items():print(p,{k:(round(x['own']['delta'],7),round(x['unit']['delta'],7)) for k,x in v['arms'].items()})
if __name__=='__main__':
    import sys
    main('--uniform-candidate' in sys.argv)

"""Exact hindsight ceiling for a feed gate choosing from the measured production rankers."""
import json
import numpy as np

from .stage import HERE, WORK
from ..organic_choices.evaluate import baselines
from ..exact_covisits.recent.release import apply, arrays, HERE as COV
from ..choice_expert.evaluate import FIT_END, TUNE_END, components, ranked_metrics
from ..observed_item_conversion.evaluate import rescored


def capacity(delta):
    gain = np.maximum(delta.max(1), 0)
    return dict(mean_oracle_delta=float(gain.mean()), feeds_can_improve=int((gain>1e-9).sum()),
                total_feeds=len(gain))


def main():
    d,_,_,archive,_ = baselines()
    f,i,y,t = [d[k].to_numpy() for k in ('feed_id','item_id','target','timestamp')]
    keys,old,new = arrays('val')
    assert keys.cast(d.select('feed_id','item_id').schema).equals(d.select('feed_id','item_id'))
    base=apply(archive['choice_release'],old,new,f,json.loads((COV/'submission.json').read_text())['calibration'])
    earlier=json.loads((HERE/'learned.json').read_text())
    z=np.load(WORK/'predictions.npz')
    raw=z['assigned']
    calibrated=rescored(base,[raw],earlier['weights']['assigned'],f)
    variants = {'trained_blend':calibrated,'standalone':raw}
    for name in ('independent','shuffled'):
        variants[name]=rescored(base,[z[name]],earlier['weights'][name],f)
    report={}
    for wave,mask in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy=f[mask],i[mask],y[mask]
        def nd(s):
            return ranked_metrics(s[mask],ff,ii,yy)[0]
        ref=nd(base)
        deltas={k:nd(v)-ref for k,v in variants.items()}
        np.testing.assert_allclose(deltas['trained_blend'].mean(),earlier['waves'][wave]['scores']['assigned']['delta'],
                                   rtol=0,atol=1e-12)
        row={}
        for name,vs in [('only_calibrated',['trained_blend']),('only_standalone',['standalone']),
                        ('calibrated_or_standalone',['trained_blend','standalone']),
                        ('three_calibrated',['trained_blend','independent','shuffled'])]:
            row[name]=capacity(np.column_stack([deltas[k] for k in vs]))
        starts,n=components(ff)
        no_anchor=~(old[mask]|new[mask])
        positive_uncovered=np.add.reduceat(yy*no_anchor,starts)
        only=positive_uncovered==np.add.reduceat(yy,starts)
        row['unwitnessed_only']={'feeds_where_all_positives_unwitnessed':int(only.sum()),
             'calibrated_or_standalone_ceiling_over_all_feeds':float(
                 np.maximum.reduce([np.zeros_like(ref),deltas['trained_blend'],deltas['standalone']])[only].sum()/len(n))}
        report[wave]=row
    (HERE/'switch-capacity.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


if __name__=='__main__':
    main()

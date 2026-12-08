"""Expose absolute calibration NDCG and replay both cohort models at the primary locked dose."""
import json
import numpy as np
from ...subtypes.evaluate import ARCHIVE,assess,compare,segment_indices
from .pilot import HERE,WORK,writer


def main():
    d=dict(np.load(ARCHIVE))
    f,i,y,b,off=(d[k] for k in ('f','i','y','b','off'));n=np.diff(off)
    def centered(x):
        return x-np.repeat(np.add.reduceat(x,off[:-1])/n,n)
    base=centered(b.astype('f8'))
    w=float(json.loads((HERE/'primary-ranking.json').read_text())['calibration']['real']['weight'])
    out={}
    for arm in ('primary','same_event'):
        info=json.loads((HERE/f'{arm}-ranking.json').read_text());residual={}
        for kind in ('real','sham','item'):
            raw=np.load(WORK/arm/f'val-{kind}.npy').astype('f8')
            residual[kind]=info['common_scale']*(centered(raw)-info['slopes'][kind]*base)
        records={}
        for part in ('fit','cal','early','late'):
            ix,_=segment_indices(off,np.flatnonzero(d[part]));yy=y[ix]
            def score(p):return assess(p.astype('f4'),f[ix],i[ix],yy)
            ref=score(b[ix]);data={'base':float(ref['ndcg'].mean())}
            for label,dose in [('this_arm_selected',float(info['calibration']['real']['weight'])),('primary_selected',w)]:
                values={k:score(b[ix]+dose*r[ix]) for k,r in residual.items()}
                data[label]=dict(dose=dose,ndcg={k:float(v['ndcg'].mean()) for k,v in values.items()},
                                 real_to_base=compare(values['real'],ref,yy),real_to_sham=compare(values['real'],values['sham'],yy))
                if part in ('early','late') and label=='this_arm_selected':
                    np.testing.assert_allclose(data[label]['ndcg']['real'],info['waves'][part]['arms']['real']['selected']['ndcg'],atol=1e-14)
            records[part]=data
        out[arm]=records
    writer('data')('frozen-comparisons',out)
if __name__=='__main__':main()

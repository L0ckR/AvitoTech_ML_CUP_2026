import json
from pathlib import Path

import numpy as np
import polars as pl

from ..data import WORK
from ..evaluate import capacity, movement
from ...choice_expert.evaluate import FIT_END,TUNE_END,components
from ...observed_item_conversion.evaluate import rescored
from ...cross_category_audience.evaluate import combine
from ...all_shards_boost.evaluate import measure
from ...organic_choices.evaluate import baselines
from ...exact_covisits.recent.release import apply, arrays, HERE as COV, WORK as BANK
from ...exact_covisits.release.features import OUT

HERE=Path(__file__).resolve().parent


def design(marginal,conditional):
    m=marginal.astype(float);c=conditional.astype(float)
    # Conditional and marginal totals measure donors, never raw event multiplicity.
    rate=(m[:,3:5]+.25)/(m[:,2:3]+1.)
    expected=c[:,:1]*rate
    deviations=np.log1p(c[:,1:])-np.log1p(expected)
    return list(deviations.T)


def main():
    raw,fit,_,archive,_=baselines()
    f,i,y,t=[raw[k].to_numpy() for k in ('feed_id','item_id','target','timestamp')]
    keys,old,new=arrays('val')
    assert keys.cast(raw.select('feed_id','item_id').schema).equals(raw.select('feed_id','item_id'))
    parent=json.loads((COV/'submission.json').read_text())
    lag=[np.fromfile(BANK/('lag-'+k)/'flags.bin','u1').reshape(-1,2)[:,0].astype(bool) for k in ('old','recent')]
    term=np.load(OUT['val']/'query_item.npy')
    np.testing.assert_array_equal(np.load(OUT['val']/'terms.npy')[term],i)
    z=np.load(WORK/'semantic-val/item.npy',mmap_mode='r')
    table=np.load(WORK/'semantic-val/query.npy',mmap_mode='r')
    np.testing.assert_array_equal(z,np.load(WORK/'action-val/item.npy',mmap_mode='r'))
    assert table.shape[2]==2*len(raw)
    masks={'early':(t>FIT_END)&(t<=TUNE_END),'late':t>TUNE_END}
    weights={};out={}
    for p,(period,flags) in enumerate([('full',(old,new)),('lag',lag)]):
        base=apply(archive['choice_release'],*flags,f,parent['calibration'])
        inputs={}
        for a,name in [(0,'actual'),(1,'order_control')]:
            me,other=np.split(table[p,a],2)
            inputs[name]=design(z[p,a,term],me)
            if not a:
                inputs['donor_control']=design(z[p,a,term],other)
                common=[np.log1p(me[:,0].astype(float))]
        inputs['exposure_only']=common
        scores={}
        for name,features in inputs.items():
            if p==0:
                scores[name],weights[name]=combine(base.astype(float),features,y,fit,f)
                np.testing.assert_array_equal(scores[name],rescored(base,features,weights[name],f))
            else:scores[name]=rescored(base,features,weights[name],f)
        result=measure(raw,base,scores)
        for wave,mask in masks.items():
            me,other=np.split(table[p,0],2)
            result[wave]['matched']={k:movement(scores['actual'],scores[k],f,i,y,mask) for k in inputs if k!='actual'}
            result[wave]['domain']={n:capacity(base,f,i,y,ex,mask) for n,ex in
                                    [('positive_direction',me[:,1]>0),('either',me[:,1:].max(1)>0),
                                     ('other_shopper',other[:,1]>0)]}
            # This is the measured change and depth accounting against the public-verified build.
            result[wave]['vs_parent']=movement(scores['actual'],base,f,i,y,mask)
        out[period]=result
        print(period,{w:{k:v['delta'] for k,v in info['scores'].items()} for w,info in result.items()},flush=True)
    (HERE/'results.json').write_text(json.dumps(dict(weights=weights,waves=out),indent=2)+'\n')

if __name__=='__main__':
    main()

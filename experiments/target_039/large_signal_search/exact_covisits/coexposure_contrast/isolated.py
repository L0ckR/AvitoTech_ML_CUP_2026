"""Follow-up after the primary result: apply only the frozen candidate-wise contrast to incumbent."""
import json

import numpy as np

from .bank import HERE, read
from ...sequential_transducer.context_readout.fit import make_baseline
from ...target_guided_updates.evaluate import FIT_END, TUNE_END, assess, compare, official_scorer


def main():
    d,b,_,_=make_baseline();f,i,t,y,cal=(d[k] for k in ('f','i','t','y','prior'))
    x=read('features');frozen=json.loads((HERE/'frozen.json').read_text());cols=frozen['fields'];weights=frozen['fixed_weights']
    def logit(k): return x[:,cols[k]].astype('f8')@np.asarray(weights[k])
    ref=logit('marginal'); scores={'incumbent':b}
    for k in ('paired','paired_sham'):
        scores[k]=(b.astype('f8')+(logit(k)-ref)).astype('f4')
    out={};judge=official_scorer()
    for tag,m in [('calibration',cal),('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        r={k:assess(v[m],f[m],i[m],y[m],judge) for k,v in scores.items()}
        out[tag]={k:compare(r[k],r['incumbent'],y[m]) for k in ('paired','paired_sham')};out[tag]['real_vs_sham']=compare(r['paired'],r['paired_sham'],y[m]);print(tag,{k:v['delta'] for k,v in out[tag].items()})
    result=dict(follow_up_after_viewing_primary=True,formula='incumbent + 1.0*(frozen unrounded paired score minus frozen unrounded marginal score)',weights_retrained=False,folds=out)
    (HERE/'isolated.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()

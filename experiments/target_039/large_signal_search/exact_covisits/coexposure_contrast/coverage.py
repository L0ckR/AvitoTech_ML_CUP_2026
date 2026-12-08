"""Did the added opportunity edges expand the actually submitted signal and improve its precision?"""
import json

import numpy as np

from .bank import HERE, read
from ..recent.evaluate import arrays
from ...target_guided_updates.evaluate import PRIOR, FIT_END, TUNE_END


def main():
    with np.load(PRIOR/'prep.npz') as r:
        feeds,ids,y,t,base,cal=(r[k] for k in ('f','i','y','t','b','prior'))
    keys,old,recent=arrays('val');np.testing.assert_array_equal(keys['feed_id'],feeds);np.testing.assert_array_equal(keys['item_id'],ids)
    cov=np.asarray(old,bool)|np.asarray(recent,bool)
    e=read('features')[:,2]>0; out={}
    for w,mask in [('calibration',cal),('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        def group(g):
            m=g&mask;return dict(rows=int(m.sum()),positives=int(y[m].sum()),feeds_with_candidate=len(np.unique(feeds[m])),
                feeds_with_positive=len(np.unique(feeds[m&(y>0)])), micro_positive_rate=float(y[m].mean()))
        out[w]={k:group(v) for k,v in {'all':np.ones(len(y),bool),'incumbent_witness':cov,'jointly_displayed':e,'display_adds_to_incumbent_witness':e&~cov,'neither':~e&~cov,'both':e&cov}.items()}
    dst=HERE/'coverage.json';dst.write_text(json.dumps(out,indent=2)+'\n');print(out,flush=True)

if __name__=='__main__':main()

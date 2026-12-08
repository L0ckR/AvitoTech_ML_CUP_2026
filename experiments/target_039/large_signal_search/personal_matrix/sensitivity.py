"""Mechanistic check: can the locked residual ranker recover a planted signal of target size?"""
import json
import numpy as np
from experiments.neural_fulltrain_20261117.compare import per_feed_ndcg
from experiments.target_039.learner.fit import TUNE_END
from .evaluate import BASE,HERE,train_predict


def main():
    with np.load(BASE) as data:
        base=dict(data)
    rng=np.random.default_rng(661240)
    noise=rng.standard_normal(len(base['feed']), dtype=np.float32)
    # Targets enter only the synthetic sensitivity test, never actual feature construction or ranking.
    shared=np.column_stack((base['raw'],base['percentile'],base['size'],base['anchor']))
    held=base['held']
    f,y,t=(base[k][held] for k in ('feed','y','t'))
    pred={'incumbent':base['ranks'][held]}
    for key,shift in [('null',0.),('injection',.55)]:
        fts=np.column_stack((shared,noise+shift*base['y'])).astype(np.float32)
        pred[key]=train_predict(fts,base,True)
    out={'delta_positive_std':.55}
    for w,mask in [('early',t<=TUNE_END),('late',t>TUNE_END)]:
        vals={k:per_feed_ndcg(f[mask],y[mask],v[mask])[1] for k,v in pred.items()}
        out[w]={k:float(v.mean()) for k,v in vals.items()}
        out[w]['injection_minus_null']=float((vals['injection']-vals['null']).mean())
    (HERE/'sensitivity.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out,flush=True)


if __name__=='__main__':
    main()

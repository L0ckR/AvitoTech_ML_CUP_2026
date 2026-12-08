"""Estimate the group-specific increment while keeping the deployed ranking as a fixed offset."""
import json
import numpy as np
import polars as pl
from scipy.optimize import minimize
from .features import HERE,WORK
from ...personal_matrix.evaluate import BASE
from ....learner.fit import TUNE_END
from ....position_permutation.refit.evaluate import official_scorer
from experiments.neural_fulltrain_20261117.compare import ordinal,per_feed_ndcg


def fit(x,base):
    mask=base['fit']; f=base['feed'][mask]; y=base['y'][mask]; a=base['anchor'][mask]
    offsets=np.r_[0,np.flatnonzero(np.diff(f))+1]; length=np.diff(np.r_[offsets,len(f)])
    scale=x[mask].std(0).clip(.05); z=x[mask]/scale
    positives=y/np.repeat(np.add.reduceat(y,offsets),length)
    def fun(b):
        logit=a+z@b
        e=np.exp(logit-np.repeat(np.maximum.reduceat(logit,offsets),length))
        p=e/np.repeat(np.add.reduceat(e,offsets),length)
        return -positives@np.log(p.clip(1e-18))/len(length)+.015*b@b, z.T@(p-positives)/len(length)+.03*b
    sol=minimize(fun,np.zeros(z.shape[1]),jac=True,method='L-BFGS-B');assert sol.success
    return (x/scale)@sol.x


def main():
    with np.load(BASE) as file: base={k:file[k] for k in ('feed','y','t','fit','held','ranks','anchor','item','size')}
    with np.load(WORK/'features.npz') as file:
        data={k:file[k] for k in file if not k.startswith('oracle') and k!='common'}
    # A true context is contrasted with a category/field-value matched shuffle.
    # Matched-shuffle versus category-only shuffle provides a second, imperfect sham contrast.
    source={}
    for field in ('f1','f2'):
        real,near,cat=(data[field+'_'+s] for s in ('real','near','category'))
        for name,x in [('paired',real-near),('placebo',near-cat)]:
            a=base['anchor']
            source[field+'_'+name]=np.column_stack((x,x*np.tanh(a)[:,None])).astype(np.float32)
    for n in ['paired','placebo']:
        source['both_'+n]=np.column_stack((source['f1_'+n],source['f2_'+n]))
    scores={'incumbent':base['ranks']}
    for k,table in source.items():
        delta=fit(table,base)
        scores[k]=ordinal(base['feed'],base['item'],base['anchor']+delta)
    judge=official_scorer();out={}
    for wave,t in [('early',base['t']<=TUNE_END),('late',base['t']>TUNE_END)]:
        w=base['held']&t;f=base['feed'][w];y=base['y'][w];fr=pl.DataFrame({'feed_id':f,'target':y})
        name={}
        for k,v in scores.items():
            _,n=per_feed_ndcg(f,y,v[w]);m=judge(fr.with_columns(pl.Series('score',v[w])))
            np.testing.assert_allclose(n.mean(),m['ndcg'],atol=1e-12,rtol=0)
            name[k]=float(n.mean())
        out[wave]={'ndcg':name,'increment':{k:name[k]-name['incumbent'] for k in name if k!='incumbent'}}
    (HERE/'isolated.json').write_text(json.dumps(out,indent=2)+'\n');print(out)

if __name__=='__main__':main()

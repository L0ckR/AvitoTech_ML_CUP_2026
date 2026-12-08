"""Change only the categorical entity number inside a frozen production ranker; preserve all other covariates."""
import json
from pathlib import Path
import lightgbm as lgb
import numpy as np
import polars as pl
from .fields import output
from .run import make_x,calibration
from ...personal_matrix.evaluate import BASE
from experiments.neural_fulltrain_20261117.compare import ordinal,per_feed_ndcg
from experiments.target_039.learner.fit import FIT_END,TUNE_END
from experiments.target_039.position_permutation.refit.evaluate import official_scorer

HERE=Path(__file__).resolve().parent
TABLE=Path('/tmp/avito-f2-entity/refined.npz')


def main():
    dest=output(TABLE)
    with np.load(BASE) as p: base=dict(p)
    with np.load(dest/'val.npz') as p: val=dict(p)
    f,i,t,y=(base[k] for k in ['feed','item','t','y']); idx=val['entity']>0
    original=val['entity']; ctrl=original.copy()
    cm=val['common'].astype(np.float32)
    # Current category, f2, entity coverage tier, group abundance and competitor fraction remain on the same row.
    wave=(t>FIT_END).astype(np.int64)+(t>TUNE_END)
    cat=val['cat'].astype(np.int64)
    f2=np.digitize(cm[:,1],[.0157,.13,.26,.39,.52,.65,.78,.91,.984])
    fmass=np.digitize(cm[:,7],[.025,.1,.25,.5,.8,.99])
    degree=np.digitize(cm[:,16],[4.,6.,8.,10.,12.,14.])
    size=np.digitize(cm[:,5],[25,51,120,220])
    stratum=(((((wave*128+cat)*10+f2)*7+fmass)*7+degree)*5+size)*2+(cm[:,14]>0)
    rng=np.random.default_rng(971330)
    keep=np.flatnonzero(idx)
    ix=keep[np.argsort(stratum[keep],kind='stable')]
    shuffled=keep[np.lexsort((rng.random(len(keep)),stratum[keep]))]
    ctrl[ix]=original[shuffled]
    report={'coverage':float(idx.mean()),'reassigned_fraction_of_known':float(np.mean(ctrl[idx]!=original[idx])),
            'only_input_column_changed':'entity; other model inputs equal'}
    judge=official_scorer()
    for arm in ['neutral','real']:
        model=lgb.Booster(model_file=str(dest/f'model_{arm}.txt'))
        x=make_x(val,arm); raw={}
        for label,group in [('original',original),('matched',ctrl),('zero',np.zeros_like(ctrl))]:
            x[:,1]=group
            raw[label]=model.predict(x,raw_score=True,num_threads=5)
        direct=raw['original']
        _,w=calibration(base,direct,None)
        mu=direct[base['fit']].mean();std=max(.05,direct[base['fit']].std())
        q=(base['ranks']-.5)/base['size']
        anchor=w[0]*(np.log(q)-np.log1p(-q))
        report[arm]={}
        for name,mask in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
            frame=pl.DataFrame({'feed_id':f[mask],'target':y[mask]})
            scores={}
            for source,s in raw.items():
                for direction,values in [('direct',s),('stack',anchor+w[1]*(s-mu)/std)]:
                    rank=ordinal(f[mask],i[mask],values[mask]); v=per_feed_ndcg(f[mask],y[mask],rank)[1]
                    off=judge(frame.with_columns(pl.Series('score',rank,dtype=pl.Float32)))
                    np.testing.assert_allclose(off['ndcg'],v.mean(),rtol=0,atol=1e-12)
                    scores[direction+'_'+source]=v
            report[arm][name]={'ndcg':{k:float(v.mean()) for k,v in scores.items()}}
            for pre in ['direct','stack']:
                for alt in ['matched','zero']:
                    diff=scores[pre+'_original']-scores[pre+'_'+alt]
                    report[arm][name][pre+'_actual_minus_'+alt]=float(diff.mean())
        print(arm,report[arm],flush=True)
    (HERE/'ablation.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__': main()

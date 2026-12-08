"""Evaluate the source residual in fixed whole-slate ranking against both label controls."""
import json
import numpy as np
import polars as pl
from .data import WORK,HERE
from ..choice_expert.evaluate import KEYS,BINS,FIT_END,TUNE_END,components,calibration,ranked_metrics,official_scorer,transfer
from ..organic_choices.evaluate import baselines
from experiments.neural_fulltrain_20261117.compare import digest

ARMS=('bracket','ordinary','permuted')


def main():
    raw,fit,_,bas,receipt=baselines()
    p=pl.read_parquet(WORK/'validation.parquet')
    assert p.select(KEYS).cast(raw.select(KEYS).schema).equals(raw.select(KEYS))
    y,f,i,t=[raw[k].to_numpy() for k in ('target','feed_id','item_id','timestamp')]
    st,sz=components(f);scores={'choice_release':bas['choice_release']};anchors=scores['choice_release'].astype(float);weights={}
    for k in ARMS:
        z=p[k].to_numpy();assert np.isfinite(z).all()
        scores[k],weights[k]=calibration(anchors,z,y,f,fit,st,sz)
    bins=json.loads(BINS.read_text())['bins'];judge=official_scorer()
    out={'training':json.loads((WORK/'training.json').read_text()),'source':json.loads((HERE/'source-audit.json').read_text()),
         'predictions_sha256':digest(WORK/'validation.parquet'),'calibrations':weights,'waves':{}}
    for w,sel in (('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END),('pooled',t>FIT_END)):
        yy,ff,ii=y[sel],f[sel],i[sel];ss=components(ff)[1]
        assert len(ss)=={'early':2069,'late':4811,'pooled':6880}[w]
        nd={};tops={}
        for k,s in scores.items():
            nd[k],tops[k]=ranked_metrics(s[sel],ff,ii,yy)
            if w!='pooled':
                check=judge(pl.DataFrame({'feed_id':ff,'target':yy,'score':s[sel].astype('f4')}))
                np.testing.assert_allclose(nd[k].mean(),check['ndcg'],rtol=0,atol=1e-12)
        np.testing.assert_allclose(nd['choice_release'].mean(),receipt['waves'][w]['metrics']['add_personal_vs_intrinsic']['ndcg'],atol=1e-12,rtol=0)
        def comp(k,j):
            d=nd[k]-nd[j]
            return {'delta_ndcg':float(d.mean()),'delta_public_length_weights':transfer(d,ss,bins),
                    'improved_feeds':int((d>1e-12).sum()),'worse_feeds':int((d< -1e-12).sum()),
                    'first_fixed':int(((yy[tops[k]]>0)&(yy[tops[j]]==0)).sum()),
                    'first_lost':int(((yy[tops[j]]>0)&(yy[tops[k]]==0)).sum())}
        c={a+'_vs_release':comp(a,'choice_release') for a in ARMS}
        for a in ('ordinary','permuted'):c['bracket_vs_'+a]=comp('bracket',a)
        out['waves'][w]={'ndcg':{k:float(z.mean()) for k,z in nd.items()},'comparisons':c}
        print(w,{k:round(n['delta_ndcg'],7) for k,n in c.items()},flush=True)
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':main()

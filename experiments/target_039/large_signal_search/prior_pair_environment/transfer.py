import json
import numpy as np
import polars as pl
from .stage import WORK,HERE
from ..reversed_exposures.preferences import FEATS,VAL_PATH,matrix
from ..exact_covisits.recent.release import apply,arrays,depths,HERE as COV
from ..organic_choices.evaluate import baselines
from ..choice_expert.evaluate import FIT_END,TUNE_END,BINS,components,ranked_metrics,official_scorer,transfer,calibration
from ..cross_category_audience.evaluate import combine

def transfer_official():
    raw,fit,_,archive,_=baselines()
    cols=['feed_id','item_id','target']
    f,i,y,t=[raw[k].to_numpy() for k in [*cols,'timestamp']]
    keys,old,new=arrays('val')
    assert keys.cast(raw.select(cols[:2]).schema).equals(raw.select(cols[:2]))
    receipt=json.loads((COV/'submission.json').read_text())
    base=apply(archive['choice_release'],old,new,f,receipt['calibration'])
    panel=pl.read_parquet(VAL_PATH,columns=[*cols,*FEATS]).sort('feed_id','item_id')
    assert panel.select(cols).cast(raw.select(cols).schema).equals(raw.select(cols))
    xx=matrix(panel);beta=np.load(WORK/'beta.npz')
    st,n=components(f);bins=json.loads(BINS.read_text())['bins']
    signals={k:xx@beta[k] for k in beta.files}
    scores={'incumbent':base};weights={}
    for name,v in signals.items():
        scores[name],weights[name]=calibration(base.astype(float),v,y,f,fit,st,n)
    for name in ['historical','shuffled']:
        label='ordinary_plus_'+name
        scores[label],weights[label]=combine(base.astype(float),[signals['ordinary'],signals[name]-signals['ordinary']],y,fit,f)
    reference=official_scorer();waves={}
    for wave,m in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy=f[m],i[m],y[m]
        s,nn=components(ff)
        nd,top,rank={},{},{}
        metrics={}
        for k,pred in scores.items():
            val=pred[m].astype('f4')
            nd[k],top[k]=ranked_metrics(val,ff,ii,yy);rank[k]=depths(val,ff,ii,yy)
            official=reference(pl.DataFrame(dict(feed_id=ff,target=yy,score=val)))['ndcg']
            np.testing.assert_allclose(nd[k].mean(),official,rtol=0,atol=1e-12)
            metrics[k]=dict(ndcg=float(official),top1_positives=int(yy[top[k]].sum()))
        assert abs(metrics['incumbent']['ndcg']-receipt['waves'][wave]['choice_release']['all']['ndcg'])<1e-12
        pairs={}
        for a,b in [('historical','incumbent'),('ordinary','incumbent'),('shuffled','incumbent'),('historical','ordinary'),
                      ('historical','shuffled'),('ordinary_plus_historical','ordinary'),
                      ('ordinary_plus_historical','ordinary_plus_shuffled')]:
            d=nd[a]-nd[b];r,p=rank[a],rank[b];ya,yb=yy[top[a]],yy[top[b]]
            pairs[a+'_vs_'+b]=dict(delta=float(d.mean()),public_length_mix=transfer(d,nn,bins),
                    first_fixed=int(((ya==1)&(yb==0)).sum()),first_lost=int(((ya==0)&(yb==1)).sum()),
                    helped=int((d>1e-12).sum()),hurt=int((d< -1e-12).sum()),
                    deep_to_top10=int(((yy>0)&(p>30)&(r<=10)).sum()),top10_to_deep=int(((yy>0)&(p<=10)&(r>30)).sum()))
        waves[wave]=dict(feeds=len(s),scores=metrics,comparisons=pairs)
        print(wave,metrics,{k:round(v['delta'],6) for k,v in pairs.items()},flush=True)
    out=dict(calibration_feeds=int(np.unique(f[fit]).size),weights=weights,waves=waves)
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':transfer_official()

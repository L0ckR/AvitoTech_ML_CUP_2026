"""Measure nearest-context property preferences on the same official validation feeds."""
import json
from types import SimpleNamespace
import numpy as np
import polars as pl
from .. import validation
from ..dec04_ensemble.mixer import C, HOST, layout
from ..dec04_signal.fit import center, fit, metric
from ..fdx_pilot import blend, verify
from .properties import OUT

CONTROLS={
    'content':(C/'dec04_neural/content/source-{split}.npy',HOST/'dec04_ensemble/strict-content'),
    'fdx':(C/'fdx-pilot-all/fdx-{split}.npy',HOST/'dec04_ensemble/historical'),
}

def run(name, features=OUT):
    source,anchors=CONTROLS[name]
    tab,co,n,g=layout('val')
    idx=np.arange(len(tab))
    u,f,t=[tab[k].to_numpy() for k in ('user_id','feed_id','timestamp')]
    fold=np.where(u>0,u,f)%5
    late=t>validation.TUNE_END
    early=(t>validation.FIT_END)&(~late)
    fit_period=t<=validation.FIT_END
    et=pl.read_parquet(blend.FLAT/'test/feeds.parquet',columns=['user_id'])['user_id'].to_numpy()
    exclude=np.r_[u[~fit_period],et]
    pool=fit_period&~np.isin(u,exclude[exclude>0])
    x=center(np.load(features/'val-features.npy'),n)
    y=np.load(blend.FLAT/'val/cand_target.npy')
    src=np.load(str(source).format(split='val'))
    anchor={stage:np.load(anchors/f'{stage}-val.npy') for stage in ('oof','temporal')}
    # Estimate taste slopes relative to a strictly source-only model, before mixing at inference.
    raw=src.astype('f4')
    params=fit(x,raw,y,n,pool)
    delta=(x@params).astype('f4')
    for k in range(5):
        row=(fit_period&(fold==k))[g]
        delta[row]=x[row]@fit(x,raw,y,n,pool&(fold!=k))
    er=early[g]
    grids={}
    for mode,a in [('source',raw),('ensemble',anchor['temporal'])]:
        grid={}
        for w in (0.,.25,.5,1.,2.):
            pred=a[er]+w*delta[er]
            grid[w]=float(metric(tab.filter(early),y[er],pred).mean())
        grids[mode]=grid
    ts,tc,tn,tg=layout('test')
    test_feats=center(np.load(features/'test-features.npy'),tn)
    test_delta=test_feats@params
    key=np.column_stack([tab['feed_id'].to_numpy()[g],np.load(blend.FLAT/'val/cand_item_id.npy')])
    valid=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),tab,g,key)
    official,sig=validation.organizer_scorer(C/'baseline.zip')
    result={'signature':sig,'fit_feeds':int(pool.sum()),'selection':grids,'parameters':params.tolist(),'metrics':{}}
    def assess(score,ctrl,mask):
        s0=metric(tab,y,ctrl)[mask]
        s1=metric(tab,y,score)[mask]
        official_value=official(valid.select('feed_id','target').with_columns(pl.Series('score',score)).filter(mask[g]))['ndcg']
        np.testing.assert_allclose(s1.mean(),official_value,rtol=0,atol=1e-10)
        pair=blend.pair(s1,s0,u[mask],f[mask])
        return dict(ndcg=float(official_value),paired=pair)
    for mode,grid in grids.items():
        w=max(grid,key=grid.get)
        if mode=='source':
            oof=forward=raw
            test=np.load(str(source).format(split='test'))
        else:
            oof=anchor['oof'];forward=anchor['temporal']
            test=np.load(anchors/'test.npy')
        pred=oof+w*delta
        result['metrics'][mode]={'weight':w,'all':assess(pred,oof,np.ones(len(n),bool)),
                               'late':assess(forward+w*delta,forward,late)}
        for stage,a in [('oof',pred),('temporal',forward+w*delta),('test',test+w*test_delta)]:
            np.save(features/f'{name}-{mode}-{stage}.npy',a.astype('f4'))
        print(name,mode,w,result['metrics'][mode],flush=True)
    (features/f'{name}.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    for name in CONTROLS: run(name)

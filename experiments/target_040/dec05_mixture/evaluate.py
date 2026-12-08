"""Measure conditional experts against a constant mixture and a permuted gate."""
import json
from types import SimpleNamespace
import numpy as np
import polars as pl
from avito_ranker.metrics import ndcg_per_feed
from .. import validation
from ..dec04_ensemble.mixer import C, HOST, layout
from ..dec04_readout.ridge import zscore
from ..dec05_history_choice.evaluate import anchor
from ..fdx_pilot import blend, verify
from .train import OUT, FAMILIES

WEIGHTS=(0., .075, .2, .4, .65, 1.)


def base(mode, stage, n):
    if mode=='strict':
        return anchor('strict_competitors',stage,n)
    return zscore(np.load(HOST/f'dec05_history_choice/density/historical-{stage}.npy'),n)


def run(mode):
    folder=OUT/mode
    f,off,n,g=layout('val')
    tf,_,nt,tg=layout('test')
    u,fi,t=[f[k].to_numpy() for k in ('user_id','feed_id','timestamp')]
    early=(t>validation.FIT_END)&(t<=validation.TUNE_END)
    late=t>validation.TUNE_END
    test_users=tf['user_id'].to_numpy()
    forbidden=np.r_[test_users,u[late]]
    early&= ~np.isin(u,forbidden[forbidden>0])
    rows=early[g]
    ne=n[early]
    oe=ne.cumsum()-ne
    assert len(ne)==2052 and late.sum()==4811
    keys=np.column_stack([fi[g],np.load(blend.FLAT/'val/cand_item_id.npy')])
    lab=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),f,g,keys)
    y=lab['target'].to_numpy()
    scorer,signature=validation.organizer_scorer(C/'baseline.zip')
    report=dict(scorer=signature,earlier_tune_feeds=int(early.sum()),families={})
    early_base=base(mode,'temporal',n)[rows]
    for family in FAMILIES:
        b=zscore(np.load(folder/f'{family}-temporal.npy'),n)[rows]
        grid={w:float(ndcg_per_feed((1-w)*early_base+w*b,y[rows],oe,ne).mean()) for w in WEIGHTS}
        w=max(grid,key=grid.get)
        report['families'][family]=dict(weight=w,early=grid[w])
    selected=max(FAMILIES,key=lambda k:report['families'][k]['early'])
    report['selected']=selected
    for stage,mask in [('oof',np.ones(len(n),bool)),('temporal',late),('test',None)]:
        ns=nt if stage=='test' else n
        a=base(mode,stage,ns)
        if mask is not None:
            pm=ndcg_per_feed(a,y,off,n)[mask]
        solo={}
        for family in FAMILIES:
            item=report['families'][family]
            p=zscore(np.load(folder/f'{family}-{stage}.npy'),ns)
            out=(1-item['weight'])*a+item['weight']*p
            if family==selected:
                write=folder/f'selected-{stage}.npy'
                np.save(write,out)
            if mask is None:
                if family==selected:
                    tk=np.column_stack([tf['feed_id'].to_numpy()[tg],np.load(blend.FLAT/'test/cand_item_id.npy')])
                    report['submission']=blend.serialize_submission(folder/'submission.parquet',out,tk,blend.TEMPLATE)
                continue
            def measured(v):
                metric=ndcg_per_feed(v,y,off,n)[mask]
                frame=lab.select('feed_id','target').with_columns(pl.Series('score',v)).filter(mask[g])
                official=float(scorer(frame)['ndcg'])
                np.testing.assert_allclose(official,metric.mean(),atol=1.e-10,rtol=0.)
                return metric,official
            solo[family], item[stage+'_standalone']=measured(p)
            after,item[stage]=measured(out)
            item[stage+'_vs_anchor']=blend.pair(after,pm,u[mask],fi[mask])
        if mask is not None:
            report[stage+'_conditional_minus_constant']=blend.pair(solo['conditional'],solo['constant'],u[mask],fi[mask])
            report[stage+'_conditional_minus_permuted']=blend.pair(solo['conditional'],solo['permuted'],u[mask],fi[mask])
    (folder/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(mode,selected,report['families'][selected],flush=True)


if __name__=='__main__':
    import sys
    run(sys.argv[1])

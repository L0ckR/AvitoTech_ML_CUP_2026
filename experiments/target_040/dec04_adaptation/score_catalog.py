"""Verify the frozen, early-selected catalog blend on out-of-fold and later predictions."""
import json
from types import SimpleNamespace

import numpy as np
import polars as pl
from avito_ranker.metrics import ndcg_per_feed

from .. import validation
from ..dec04_ensemble.mixer import C, HOST, layout
from ..dec04_readout.ridge import zscore
from ..fdx_pilot import blend, verify
from .catalog import OUT


def main():
    choice=json.loads((OUT/'early-blends.json').read_text())
    ratio=choice['dec04_adaptation/full-catalog/temporal-val.npy']['weight']
    if ratio!=.3:raise ValueError('Frozen catalog weight changed')
    donor=HOST/'dec05_history_choice/density'
    scorer, signature=validation.organizer_scorer(C/'baseline.zip')
    report=dict(weight=ratio,scorer=signature,waves={})
    for mode,source in [('temporal','temporal-val'),('oof','oof-val'),('test','oof-test')]:
        split='test' if mode=='test' else 'val'
        table,off,n,g=layout(split)
        ids=table['feed_id'].to_numpy()
        keys=np.column_stack((ids[g],np.load(blend.FLAT/split/'cand_item_id.npy')))
        base=zscore(np.load(donor/f'historical-{mode}.npy'),n)
        comp=zscore(np.load(OUT/f'{source}.npy'),n)
        scores=(1-ratio)*base+ratio*comp
        if mode=='test':
            report['submission']=blend.serialize_submission(OUT/'historical-catalog-submission.parquet',scores,keys,blend.TEMPLATE)
            continue
        labels=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),table,g,keys)
        mask=table['timestamp'].to_numpy()>validation.TUNE_END if mode=='temporal' else np.ones(len(n),bool)
        parts={}
        for name,value in [('base',base),('blend',scores),('catalog',comp)]:
            parts[name]=ndcg_per_feed(value,labels['target'].to_numpy(),off,n)[mask]
            frame=labels.select('feed_id','target').with_columns(pl.Series('score',value)).filter(mask[g])
            np.testing.assert_allclose(scorer(frame)['ndcg'],parts[name].mean(),rtol=0,atol=1.e-10)
        report['waves'][mode]={k:float(v.mean()) for k,v in parts.items()}
        report['waves'][mode]['paired']=blend.pair(parts['blend'],parts['base'],table['user_id'].to_numpy()[mask],ids[mask])
    np.testing.assert_allclose(report['waves']['temporal']['blend'],choice['dec04_adaptation/full-catalog/temporal-val.npy']['late'],atol=1e-8)
    (OUT/'catalog-blend.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


if __name__=='__main__':
    main()

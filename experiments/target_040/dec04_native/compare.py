"""Audit the new and original small source panels against the official scorer."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import polars as pl
from avito_ranker.metrics import ndcg_per_feed
from .. import validation
from ..dec04_exposure.fit import OUT
from ..dec04_ensemble.mixer import C,layout
from ..fdx_pilot import blend, verify

def main():
    meta,off,n,g=layout('val')
    keys=np.column_stack([meta['feed_id'].to_numpy()[g],np.load(blend.FLAT/'val/cand_item_id.npy')])
    lab=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),meta,g,keys)
    y=lab['target'].to_numpy()
    ts=meta['timestamp'].to_numpy()
    masks={'all':np.full(len(n),True),'early':(ts>validation.FIT_END)&(ts<=validation.TUNE_END),'late':ts>validation.TUNE_END}
    scorer,signature=validation.organizer_scorer(C/'baseline.zip')
    scores={};absolute={}
    for folder,label in [(OUT,'previous'),(OUT/'global-panel','global')]:
        for arm in ('uniform','uniform_corrected','adapted','corrected'):
            file=folder/f'{arm}-val.npy'
            if not file.exists():continue
            p=np.load(file)
            v=ndcg_per_feed(p,y,off,n)
            check=lab.select('feed_id','target').with_columns(pl.Series('score',p))
            name=label+'_'+arm
            absolute[name]={k:float(scorer(check.filter(m[g]))['ndcg']) for k,m in masks.items()}
            for k,m in masks.items(): np.testing.assert_allclose(v[m].mean(),absolute[name][k],atol=1e-10,rtol=0)
            scores[name]=v
    diffs={}
    for left,right in [('global_corrected','previous_corrected'),('global_uniform','previous_uniform'),
                       ('global_adapted','global_uniform'),('global_corrected','global_uniform_corrected'),
                       ('global_corrected','global_adapted'),('global_uniform_corrected','global_uniform')]:
        if not {left,right}<=set(scores):continue
        diffs[left+' minus '+right]={w:blend.pair(scores[left][m],scores[right][m],
                meta['user_id'].to_numpy()[m],meta['feed_id'].to_numpy()[m]) for w,m in masks.items()}
    rep=dict(click_feeds_per_arm=32768,organizer=signature,absolute=absolute,differences=diffs)
    print(absolute,flush=True)
    Path(__file__).with_name('source-comparison.json').write_text(json.dumps(rep,indent=2)+'\n')

if __name__=='__main__':main()

"""Align the prior 20% LambdaMART on its OOF, chronological and deployment rosters."""
import numpy as np
import polars as pl
from .. import validation
from ..fdx_pilot import blend
from .mixer import C, HOST, layout

OUT=HOST/'dec04_ensemble/previous-tree'
SRC=C/'fdx-refine-20pct/prior-tree'


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    for split in ('val','test'):
        t,off,n,g=layout(split)
        keys=pl.DataFrame({'feed_id':t['feed_id'].to_numpy()[g],
                           'item_id':np.load(blend.FLAT/split/'cand_item_id.npy')})
        names=['oof','temporal'] if split=='val' else ['test']
        for name in names:
            d=pl.read_parquet(SRC/f'{name}.parquet',columns=[*validation.KEYS,'score'])
            x=keys.join(d,on=validation.KEYS,maintain_order='left',how='left',validate='1:1')['score'].to_numpy()
            if np.isfinite(x).sum()!=len(d):raise ValueError('Key mismatch')
            if name=='temporal':
                held=(t['timestamp'].to_numpy()>validation.FIT_END)[g]
                if not np.array_equal(held,np.isfinite(x)):raise ValueError('Incomplete time holdout')
                x=np.where(held,x,0)
            if not np.isfinite(x).all():raise ValueError('Incomplete prediction')
            np.save(OUT/(f'{name}-val.npy' if split=='val' else 'test.npy'),x.astype('f4'))

if __name__=='__main__':main()

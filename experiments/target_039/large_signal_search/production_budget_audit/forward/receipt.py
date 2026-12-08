"""Verify all canonical predictions and the rank-neutral replacement without labels."""
import json
from pathlib import Path
import numpy as np
import polars as pl

from .replay import HERE, KEYS, ROOT, WORK, digest, table_name, write


def main():
    key=pl.read_parquet(ROOT/'val/keys.parquet')
    assert len(key)==1389971 and key.select(KEYS).equals(pl.read_parquet(WORK/'val-keys.parquet').select(KEYS))
    arms=['native','old8','real8','real64','real512','sham512',*[f'panel{i}' for i in range(8)],
          'views_only','engagement_only','history_only','sham8']
    records={}
    for arm in arms:
        p=WORK/f'val-{arm}.npy';scores=np.load(p,mmap_mode='r')
        record=json.loads((HERE/f'val-{arm}.json').read_text())
        assert scores.dtype==np.float32 and scores.shape==(len(key),) and np.isfinite(scores).all()
        assert digest(p)==record['prediction_sha256']
        if arm!='native':
            assert digest(ROOT/'val'/(table_name(arm)+'.npy'))==record['keyed_table_sha256']
        records[arm]=dict(score=digest(p),table=record.get('keyed_table_sha256'),size=len(scores))
    assert records['native']['score']==records['old8']['score']
    assert records['panel0']['score']==records['real8']['score']
    panels=json.loads((HERE.parent/'panels.json').read_text())['panels']
    assert len(set(np.concatenate(panels)))==64
    write(HERE/'receipt.json',dict(rows=len(key),finite_all=True,exact_same_scores_native_old8=len(key),
        exact_same_scores_separate_real8_panel0=len(key),panel_source=panels,arms=records,
        source_sha256=digest(ROOT/'source.json'),folds_by_key_sha256=json.loads((HERE/'val-old8.json').read_text())['roster_sha256'],
        table_keys_sha256=digest(ROOT/'val/keys.parquet')))


if __name__=='__main__':main()

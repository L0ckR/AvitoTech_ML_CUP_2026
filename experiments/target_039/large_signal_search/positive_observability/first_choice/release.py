"""Assemble a frozen local submission against the verified public parent and official template."""
import json
import sys
from hashlib import sha256
import numpy as np
import polars as pl
from evaluate import write_submission
from ...exact_covisits.recent.release import OUT as PARENT
from ...exact_covisits.release.submit import choice
from .roster import HERE,WORK,write
from .evaluate import corrections


def release(arm):
    official=json.loads((HERE/'official.json').read_text());dose=official['dose'][arm]
    assert dose>0 and all(w['arms'][arm]['own']['delta']>0 for w in official['waves'].values())
    receipt=json.loads((PARENT.parent/'submission.json').read_text());assert choice.digest(PARENT)==receipt['sha256']
    parent=pl.read_parquet(PARENT).sort(choice.KEYS);f=parent['feed_id'].to_numpy()
    off=np.r_[0,1+np.flatnonzero(np.diff(f)),len(f)]
    z=corrections('test',off)[arm]
    base=parent['score'].to_numpy()
    score=(base.astype('f8')+dose*z).astype('f4');assert np.isfinite(score).all()
    path=HERE/('submission-source-'+arm.replace('_','-')+'.parquet')
    tmp=path.with_suffix('.tmp.parquet');write_submission(parent.select(choice.KEYS).with_columns(pl.Series('score',score)),choice.TEMPLATE,tmp)
    read=pl.read_parquet(tmp);template=pl.read_parquet(choice.TEMPLATE)
    assert read.schema==template.schema and read.select(choice.KEYS).equals(template.select(choice.KEYS))
    np.testing.assert_array_equal(read.sort(choice.KEYS)['score'],score)
    tmp.replace(path)
    write('submission-'+arm,dict(filename=path.name,sha256=choice.digest(path),parent=receipt['sha256'],
                template=choice.digest(choice.TEMPLATE),rows=len(base),feeds=len(off)-1,arm=arm,alpha=dose))
if __name__=='__main__':release(sys.argv[1])

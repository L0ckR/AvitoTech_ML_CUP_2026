"""Calibration-only headroom of existing own frozen teachers, using unscaled logits."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from ..evaluate import DATA, KEY, keyed_scores
from ...target_guided_updates.evaluate import assess

HERE=Path(__file__).resolve().parent
CURRENT=Path('/tmp/avito-retrieved-history-ranker/predictions/retr16-muon42-4-val.parquet')
ARCHIVE=Path('/tmp/avito-cross-source-stack/strong-val.parquet')


def main():
    with np.load(DATA) as z:
        f,i,y,off,cal=(z[k] for k in ('f','i','y','off','cal'))
    key=pl.DataFrame({'feed_id': f,'item_id':i})
    old=pl.read_parquet(ARCHIVE).sort(KEY)
    assert old.select(KEY).cast(key.schema).equals(key)
    selected=np.repeat(cal,np.diff(off))
    f,i,y=(a[selected] for a in (f,i,y))
    start=np.r_[0,np.flatnonzero(f[1:]!=f[:-1])+1];size=np.diff(np.r_[start,len(f)])
    positive=np.add.reduceat(y.astype(float),start)
    arms={col:old[col].to_numpy()[selected] for col in ('r02_source','hstu_source','softmax_source','hstu_noaux_source','catboost_source')}
    arms['hstu_family']=np.mean([arms[x] for x in ('hstu_source','softmax_source','hstu_noaux_source')],axis=0,dtype='f8')
    arms['heterogeneous']=np.mean([arms[x] for x in ('r02_source','hstu_source','catboost_source')],axis=0,dtype='f8')
    arms['retrieved_after_four_shards']=keyed_scores(CURRENT,key)[selected]
    rows={}
    for name,value in arms.items():
        q=value.astype('f8')-np.repeat(np.maximum.reduceat(value,start),size)
        q-=np.repeat(np.log(np.add.reduceat(np.exp(q),start)),size)
        ce=-np.add.reduceat(y*q,start)/positive
        ref=assess(value.astype('f4'),f,i,y)
        rows[name]={'full_ndcg':float(ref['ndcg'].mean()),'mean_listwise_CE':float(ce.mean()),
                    'mean_teacher_mass_of_positive_set':float(np.add.reduceat(y*np.exp(q),start).mean())}
    result={'cal_feeds':len(size),'cal_candidates':len(f),'records':rows,
            'no_holdout_or_public_model_selection':True,'unit_temperature':True}
    (HERE/'calibration.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

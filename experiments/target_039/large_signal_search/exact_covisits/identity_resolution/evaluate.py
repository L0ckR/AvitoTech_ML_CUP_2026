"""Official validation, including an exact upper bound for reranking newly supported items."""
import json

import numpy as np
import polars as pl

from ..recent.evaluate import arrays
from ...supervised_item_identity.evaluate import fit_weight
from ...target_guided_updates.consensus.evaluate import inputs
from ...target_guided_updates.evaluate import FIT_END, TUNE_END, assess, components, official_scorer, compare
from ...sequential_transducer.data import RAW
from .map_ids import HERE, WORK, SOURCES


def official_missing():
    root=RAW['val']/'impressions'
    out={}
    for name,(a,b) in SOURCES.items():
        rows=pl.scan_parquet(str(root/'*.parquet')).select(a,b).explode(a,b,empty_as_null=False,keep_nulls=False)
        bad=pl.col(a).is_null()|(pl.col(a)<=0)
        out[name]=rows.select(pl.len().alias('occurrences'),bad.sum().alias('absent_id'),
                              (bad&(pl.col(b)>=0)).sum().alias('absent_id_known_index')).collect().row(0,named=True)
    return out


def main():
    d,_=inputs()
    base,f,i,y,t,cal=(d[k] for k in ('b','f','i','y','t','prior'))
    key,old,recent=arrays('val')
    np.testing.assert_array_equal(f,key['feed_id']);np.testing.assert_array_equal(i,key['item_id'])
    go,gn=(np.load(WORK/k/'gained.npy') for k in ('old','recent'))
    assert go.dtype==gn.dtype==bool and len(go)==len(gn)==len(f)
    gain=go|gn
    unique=gain&~(old|recent)
    score,fit=fit_weight(base,gain.astype('f8'),d)
    result=dict(calibration=fit,official_missing=official_missing(),waves={})
    judge=official_scorer()
    for w,mask in [('calibration',cal),('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy=f[mask],i[mask],y[mask]
        st,_=components(ff)
        b=base[mask]
        ref=assess(b,ff,ii,yy,judge)
        real=assess(score[mask],ff,ii,yy,judge)
        change=gain[mask]
        # Split selected positives and selected negatives; preserve all original score ties and rankings
        # inside the unselected group. Equal scores inside each label-pure extreme do not affect DCG.
        oracle=np.where(change,np.where(yy>0,float(b.max())+1.,float(b.min())-1.),b)
        ideal=assess(oracle,ff,ii,yy,judge)
        coverage={}
        for name,flag in [('new_old_bank',go),('new_recent_bank',gn),('new_in_at_least_one_bank',gain),
                          ('previously_no_bank',unique)]:
            flag=flag[mask]
            coverage[name]=dict(rows=int(flag.sum()),feeds=int(np.maximum.reduceat(flag,st).sum()),
                                positives=int(yy[flag].sum()))
        result['waves'][w]=dict(feeds=len(st),rows=len(yy),positives=int(yy.sum()),base_ndcg=ref['summary']['ndcg'],
                                ndcg=real['summary']['ndcg'],delta=compare(real,ref,yy),
                                oracle_ndcg=ideal['summary']['ndcg'],oracle_delta=compare(ideal,ref,yy)['delta'],
                                coverage=coverage)
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()

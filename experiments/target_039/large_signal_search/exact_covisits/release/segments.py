"""Package the archived base with the two ranges retained by consecutive OOF checks."""
import json
import tempfile
from pathlib import Path
import numpy as np
import polars as pl
from evaluate import write_submission
from .submit import choice,reconstruct_choice,HERE,WITNESS,KEYS,verified_frame
from ..audit.segment import apply
from ..data import SHARED,WORK
from ...organic_choices.evaluate import baselines
from ...choice_expert.evaluate import FIT_END,TUNE_END,components,ranked_metrics,official_scorer

OUT=HERE/'submission-choice-witness-by-length.parquet'
def predict(base,flag,f,selected,coeff):
    st,n=components(f)
    eligible=np.zeros(len(n),bool)
    for lo,hi in selected:eligible|=(n>=lo)&(n<=hi)
    m=np.repeat(eligible,n)
    transformed=apply(base,flag,coeff,st,n)
    return np.where(m,transformed,base),eligible

def main():
    replay=json.loads((HERE.parent/'audit/segment.json').read_text())
    strict=replay['variants']['strict_first_half_base']; frozen=replay['variants']['archived_choice_release']
    ranges=frozen['passed'];coeff=frozen['first_half_bonus']
    assert strict['passed']==ranges
    expected=[[1,50],[120,10000]]
    assert ranges==expected
    raw,_,_,vbase,_=baselines()
    f,t,i,y=[raw[k].to_numpy() for k in ['feed_id','timestamp','item_id','target']]
    data=pl.read_parquet(SHARED/'query.parquet',columns=['wave',*KEYS])
    sel=(data['wave']=='v').to_numpy()
    assert data.filter(pl.Series(sel)).select(KEYS).cast(raw.select(KEYS).schema).equals(raw.select(KEYS))
    flag=np.memmap(WORK/'scores.bin',mode='r',dtype='f4').reshape(-1,2,7)[sel,0,1]>0
    full,_=predict(vbase['choice_release'],flag,f,ranges,coeff)
    judge=official_scorer(); stats={}
    for w,m in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy=f[m],i[m],y[m]
        st,n=components(ff);rows={}
        nd,top=ranked_metrics(full[m],ff,ii,yy)
        np.testing.assert_allclose(judge(pl.DataFrame(dict(feed_id=ff,target=yy,score=full[m])))['ndcg'],nd.mean(),atol=1e-12,rtol=0)
        for name,value in vbase.items():
            b,bt=ranked_metrics(value[m],ff,ii,yy);diff=nd-b
            def part(ok):
                z=diff[ok]
                return dict(feeds=int(ok.sum()),baseline=float(b[ok].mean()),ndcg=float(nd[ok].mean()),
                            delta=float(z.mean()),pos_first_fixed=int(((yy[top[ok]]>0)&(yy[bt[ok]]==0)).sum()),
                            pos_first_lost=int(((yy[top[ok]]==0)&(yy[bt[ok]]>0)).sum()))
            rows[name]={tag:part(ok) for tag,ok in [('all',n>0),('short',n<=50),('middle',(n>50)&(n<120)),('long',n>=120)]}
        np.testing.assert_allclose(rows['choice_release']['all']['delta'],frozen['applied'][w]['raw'],atol=1e-12,rtol=0)
        stats[w]=rows
    keys,base,st,n,old=reconstruct_choice()
    wa=json.loads((HERE/'test-features.json').read_text())
    assert choice.digest(WITNESS)==wa['witness_parquet_sha256']
    flag=pl.read_parquet(WITNESS).sort(KEYS)
    assert flag.select(KEYS).cast(keys.schema).equals(keys)
    pred,eligible=predict(base,flag['any_witness'].to_numpy(),keys['feed_id'].to_numpy(),ranges,coeff)
    inactive=~np.repeat(eligible,n)
    np.testing.assert_array_equal(pred[inactive],base[inactive])
    assert np.isfinite(pred).all()
    with tempfile.NamedTemporaryFile(dir=HERE,suffix='.parquet',delete=False) as ftemp:tmp=Path(ftemp.name)
    try:
        write_submission(keys.with_columns(pl.Series('score',pred)),choice.TEMPLATE,tmp)
        check=pl.read_parquet(tmp)
        assert check.schema==choice.SCHEMA
        assert check.select(KEYS).equals(pl.read_parquet(choice.TEMPLATE,columns=KEYS))
        np.testing.assert_array_equal(check.sort(KEYS)['score'].to_numpy(),pred)
        tmp.replace(OUT)
    finally:
        if tmp.exists():tmp.unlink()
    receipt=dict(segments=ranges,calibration=coeff,official=stats,validation_result_checked='official full NDCG',
                 test_rows=len(keys),test_feeds=len(st),eligible_test_feeds=int(eligible.sum()),inactive_test_rows=int(inactive.sum()),
                 qid_iid_schema_and_order='verified',sha256=choice.digest(OUT),file=OUT.name)
    (HERE/'submission-by-length.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print([(w,[(key,v['all']['delta']) for key,v in row.items()]) for w,row in stats.items()],receipt['sha256'],flush=True)
if __name__=='__main__':main()

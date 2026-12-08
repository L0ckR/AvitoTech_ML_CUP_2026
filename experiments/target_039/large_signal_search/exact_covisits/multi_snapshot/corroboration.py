"""Look for a genuinely additional donor even when the two released banks supply another one."""
import json
import numpy as np
import polars as pl
from .data import HERE,WORK
from ..recent.evaluate import arrays
from ..recent.release import apply
from ...organic_choices.evaluate import baselines
from ...cross_category_audience.evaluate import combine
from ...choice_expert.evaluate import FIT_END,TUNE_END,BINS,components,official_scorer,transfer
from ..audit.replay import gains

def signals(split):
    keys,o,r=arrays(split);known=o|r;counts=np.fromfile(WORK/split/'person-counts.bin','i4').reshape(-1,4)
    original=pl.read_parquet(WORK/split/'features.parquet')
    assert np.array_equal(original['direct_new'],(counts[:,0]>0)&~known)
    assert not np.any(original['cross_only'].to_numpy() & (counts[:,1]==0))
    return keys,o,r,{k:known&(z>0) for k,z in zip(['additional_direct','cross','repeat','sham'],counts.T)}
def main():
    rr,fit,_,archive,_=baselines();ff,ii,yy,tt=[rr[n].to_numpy() for n in ('feed_id','item_id','target','timestamp')]
    key,o,r,v=signals('val');assert key.equals(rr.select('feed_id','item_id').cast(key.schema))
    receipt=json.loads((HERE.parent/'recent/submission.json').read_text());base=apply(archive['choice_release'],o,r,ff,receipt['calibration'])
    arms={'combined':['additional_direct','cross','repeat'],'fake':['additional_direct','sham','repeat'],'extra_people':['additional_direct','cross'],
          'direct':['additional_direct'],'repeat':['repeat'],'cross':['cross']}
    pred={'base':base};weights={}
    for k,tags in arms.items():pred[k],weights[k]=combine(base.astype(float),[v[j] for j in tags],yy,fit,ff)
    st,n=components(ff);split=np.median(tt[st][fit[st]])
    for k,m in [('first_old_half',fit&(tt<=split)),('second_old_half',fit&(tt>split))]:
        pred[k],weights[k]=combine(base.astype(float),[v[j] for j in arms['combined']],yy,m,ff)
    result={};bins=json.loads(BINS.read_text())['bins'];judge=official_scorer()
    for wave,m in [('early',(tt>FIT_END)&(tt<=TUNE_END)),('late',tt>TUNE_END)]:
        f,y,i=ff[m],yy[m],ii[m];st,n=components(f);rank0,nd0,_=gains(base[m],f,y,i)
        stats={};coverage={}
        for k,flag in v.items():
            x=flag[m];coverage[k]=dict(rows=int(x.sum()),positive=int((x&(y>0)).sum()),deep=int((x&(y>0)&(rank0>30)).sum()))
        for k,z in pred.items():
            rank,nd,_=gains(z[m],f,y,i);delta=nd-nd0
            np.testing.assert_allclose(judge(pl.DataFrame(dict(feed_id=f,target=y,score=z[m])))['ndcg'],nd.mean(),atol=1e-12,rtol=0)
            stats[k]=dict(ndcg=float(nd.mean()),delta=float(delta.mean()),public_length_reweighted=float(transfer(delta,n,bins)),improved=int((delta>1e-12).sum()),harmed=int((delta< -1e-12).sum()),
                          deep_to_top10=int(((rank0>30)&(rank<=10)&(y>0)).sum()),deep_to_top30=int(((rank0>30)&(rank<=30)&(y>0)).sum()))
        result[wave]=dict(coverage=coverage,metrics=stats)
    (HERE/'corroboration.json').write_text(json.dumps(dict(arms=arms,weights=weights,waves=result),indent=2)+'\n')
    print({w:{k:round(z['delta'],8) for k,z in a['metrics'].items()} for w,a in result.items()},flush=True)
if __name__=='__main__':main()

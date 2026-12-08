"""Keep the released and organic coefficients frozen; age both donor banks by four days."""
import json
import numpy as np
import polars as pl
from .evaluate import HERE,WORK,SHARED,RECEIPT,scores,apply_release
from ..organic_choices.evaluate import baselines
from ..choice_expert.evaluate import FIT_END,TUNE_END,components,ranked_metrics,BINS,transfer
from ..exact_covisits.recent.data import WORK as BANK
from ..exact_covisits.audit.segment import apply

def main():
    result=json.loads((HERE/'results.json').read_text());rr,_,_,bas,_=baselines()
    sr=pl.read_parquet(SHARED/'query.parquet',columns=['wave']);valid=(sr['wave']=='v').to_numpy()
    source=np.memmap(WORK/'scores-lag.bin',dtype='f4',mode='r').reshape(len(sr),22)[valid];features=scores(source)
    flags=[np.fromfile(BANK/('lag-'+k)/'flags.bin','u1').reshape(-1,2)[:,0]>0 for k in ['old','recent']]
    f,y,i,t=[rr[k].to_numpy() for k in ['feed_id','target','item_id','timestamp']];assert all(len(z)==len(f) for z in flags)
    base=apply_release(bas['choice_release'],*flags,f,json.loads(RECEIPT.read_text())['calibration']);st,n=components(f);bins=json.loads(BINS.read_text())['bins']
    old_receipt=json.loads((RECEIPT.parent/'lag.json').read_text())
    pred={'frozen':base}
    for k in ['after_before','single_anchor','donor_window_swapped','within_category','within_category_single','within_category_shuffled','next_topic','previous_topic','topic_frequency']:
        v=result['weights'][k];pred[k]=apply(base,features[k],dict(base=v['base'],expert_standardized=v['expert'],scale=v['scale']),st,n)
    out={}
    for name,sel in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,yy,ii=f[sel],y[sel],i[sel];s,ns=components(ff);nd={k:ranked_metrics(v[sel],ff,ii,yy)[0] for k,v in pred.items()};origin=ranked_metrics(bas['choice_release'][sel],ff,ii,yy)[0]
        np.testing.assert_allclose((nd['frozen']-origin).mean(),old_receipt['waves'][name]['delta_to_choice'],atol=1e-12,rtol=0)
        out[name]=dict(feeds=len(s),mean_contributing_pairs=float(source[sel,0][s].mean()),metrics={k:dict(ndcg=float(score.mean()),delta=float((score-nd['frozen']).mean()),public_mix=float(transfer(score-nd['frozen'],ns,bins))) for k,score in nd.items()})
    (HERE/'lag.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()

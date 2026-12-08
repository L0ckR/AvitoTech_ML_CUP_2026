"""Replay and verify the surrogate recipient using only frozen keyed CPU arrays."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from experiments.neural_fulltrain_20261117.compare import ordinal
from ....choice_expert.evaluate import calibration, centered
from ....cross_category_audience.evaluate import combine
from ....exact_covisits.recent.evaluate import arrays
from ....graph_tokens_full.evaluate import map_to_archive
from ....target_guided_updates.evaluate import assess,components,digest,official_scorer
from ....r02_tuning.run import write
from .common import SEEDS
from .run import HERE,WORK


def main():
    choice=pl.read_parquet('/tmp/avito-choice-expert/validation-predictions-equal-42-666.parquet')
    co,old,new=arrays('val')
    assert choice.select(co.columns).cast(co.schema).equals(co)
    feeds=co['feed_id'].to_numpy();items=co['item_id'].to_numpy()
    y=choice['target'].to_numpy();raw=(choice['direct'].to_numpy().astype('f8')-choice['intrinsic'].to_numpy().astype('f8'))
    pubs=[];refits=[]
    for seed in SEEDS:
        with np.load(WORK/f'seed-{seed}.npz') as pack:
            if not pubs:rows,fold=pack['rows'],pack['row_fold']
            np.testing.assert_array_equal(rows,pack['rows']);np.testing.assert_array_equal(fold,pack['row_fold'])
            pubs.append(pack['production']);refits.append(pack['full2pass'])
    f,i,y,raw=feeds[rows],items[rows],y[rows],raw[rows];st,n=components(f);fit=fold>=0
    ranks=ordinal(f,i,np.mean([ordinal(f,i,x) for x in pubs],axis=0))
    anchor=centered(map_to_archive(ranks,np.mean(pubs,axis=0,dtype='f8'),f,i),st,n)
    with_choice,w=calibration(anchor,raw,y,f,fit,st,n)
    prior,c=combine(with_choice,[old[rows],new[rows]],y,fit,f)
    mapped=[map_to_archive(x,p,f,i).astype('f8')-p for x,p in zip(refits,pubs)]
    full=(prior.astype('f8')+np.mean(mapped,axis=0)).astype('f4')
    file=WORK/'surrogate-early.npz'
    tmp=WORK/'single-export-writing.npz'
    np.savez(tmp,rows=rows,row_fold=fold,feed_id=f,item_id=i,prior=prior,with_full2pass=full)
    tmp.replace(file)
    judge=official_scorer()
    nd={k:float(assess(v[~fit],f[~fit],i[~fit],y[~fit],judge)['ndcg'].mean()) for k,v in [('production',prior),('full2pass',full)]}
    official=HERE/'results.json'
    if official.exists():
        base=json.loads(official.read_text())['earlier']['fixed_surrogate']['ndcg']
        assert all(abs(base[k]-v)<1e-12 for k,v in nd.items())
    out=dict(path=str(file),rows=len(rows),fit_feeds=int(fit[st].sum()),held_feeds=int((~fit[st]).sum()),ndcg=nd,
             array_file_sha256=digest(file),choice=w,covisits=c)
    write(HERE/'surrogate-export.json',out);print(out,flush=True)
if __name__=='__main__':main()

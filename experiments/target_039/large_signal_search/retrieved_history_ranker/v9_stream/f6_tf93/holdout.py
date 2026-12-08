"""Evaluate native models on the 326 real, predeclared source holdout menus."""
import argparse
import hashlib
import numpy as np
import polars as pl

from . import predict, worker as w
from ...performance_audit.source_holdout import compact, v9, metrics


def run(f6step=None):
    truthcard=w.read(compact.RECEIPT);r=w.read(compact.HERE/'results.json')
    if w.ev.sha(compact.TRUTH)!=truthcard['truth_sha'] or w.ev.sha(compact.ROSTER)!=truthcard['roster_sha']:
        raise ValueError('Held sources changed')
    with np.load(compact.ROSTER) as j:roster=dict(j)
    with np.load(compact.TRUTH) as j:truth=dict(j)
    sh,ds=v9.prepared();np.testing.assert_array_equal(sh.feed,roster['feed_id'])
    ids=np.flatnonzero(roster['primary']);assert len(ids)==326
    take=np.repeat(roster['primary'],sh.size); names={};provenance={}
    if f6step is None:
        for stage in (128,512):
            path=w.learn.ROOT/'v9-adam23-gpu'/f'{stage}.pt';sha=w.ev.sha(path)
            if sha!=w.read(path.parent/f'{stage}-val.json')['ckpt_sha']:raise ValueError('Different native weights')
            model=w.data.source_model();model.load_state_dict(w.packed.load(path)['model']);name=f'v9_{stage}'
            names[name]=predict.predict_rows(model,ds,ids,'cpu')[take];provenance[name]=sha
        tag='v9'
    else:
        model=predict.network(f6step,'cpu');name=f'f6_{f6step}';tag=name
        names[name]=predict.predict_rows(model,ds,ids,'cpu')[take];provenance[name]=w.ev.sha(w.JOB/f'{f6step}.pt')
    feed=np.repeat(sh.feed,sh.size)[take];items=sh.iid[take]
    raw=pl.DataFrame(dict(feed_id=feed,item_id=items,**names)).sort(w.ev.KEY)
    graph=pl.read_parquet(compact.WORK/'scores.parquet').join(raw.select(w.ev.KEY),on=w.ev.KEY,how='semi').sort(w.ev.KEY)
    ytable=pl.DataFrame(dict(feed_id=truth['f'],item_id=truth['i'],y=truth['y'])).join(raw.select(w.ev.KEY),on=w.ev.KEY,how='semi').sort(w.ev.KEY)
    if not graph.select(w.ev.KEY).equals(raw.select(w.ev.KEY)) or not ytable.select(w.ev.KEY).equals(raw.select(w.ev.KEY)):raise ValueError('Holdout key mismatch')
    f,i,y=(ytable[k].to_numpy() for k in ('feed_id','item_id','y'));off=np.r_[0,np.flatnonzero(np.diff(f))+1,len(f)]
    g=graph['meanpool_512'].to_numpy(); values={'graph512':g}
    for name in names:
        v=raw[name].to_numpy();values[name]=v
        values['trio_'+name]=((2*g+w.ev.standardized(v,off))/3).astype('f4')
    scored={k:w.ev.assess(v,f,i,y,w.ev.official_scorer()) for k,v in values.items()}
    fq=f[off[:-1]];strict=np.isin(fq,sh.feed[roster['reliable']&(roster['p_random']>=.8)])
    report={}
    for name,mask in [('primary',np.ones(len(fq),bool)),('strict',strict)]:
        assert int(mask.sum())==r['out'][name]['feeds']
        result={k:dict(ndcg=float(s['ndcg'][mask].mean()),vs_graph=float((s['ndcg'][mask]-scored['graph512']['ndcg'][mask]).mean()),
                       top1_helped=int((y[s['top']][mask]>y[scored['graph512']['top']][mask]).sum()),top1_hurt=int((y[s['top']][mask]<y[scored['graph512']['top']][mask]).sum())) for k,s in scored.items()}
        np.testing.assert_allclose(result['graph512']['ndcg'],r['out'][name]['ndcg']['meanpool_512'],rtol=0,atol=1e-12)
        report[name]=result
    path=w.JOB/f'holdout-{tag}.parquet';raw.write_parquet(path)
    w.ev.write_report(w.HERE/f'holdout-{tag}.json',dict(candidates=len(f),feeds=len(fq),results=report,models=provenance,pred_sha=w.ev.sha(path),graph_sha=r['score_file_sha']))
    print('Source holdout',tag,{k:v['ndcg'] for k,v in report['primary'].items()},flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--step',type=int);run(cli.parse_args().step)

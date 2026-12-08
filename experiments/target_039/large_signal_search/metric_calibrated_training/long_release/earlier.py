"""Replay the two gated components on the earlier graph transfer roster."""
import json

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import ordinal
from ...choice_expert.evaluate import calibration, centered
from ...cross_category_audience.evaluate import combine as calibrate_witnesses
from ...exact_covisits.recent.evaluate import arrays
from ...graph_tokens_full import data as graph_data
from ...graph_tokens_full.evaluate import map_to_archive
from ...graph_tokens_full.run import ARMS, SEEDS
from ...order_conditioned_ranker.release import HERE as ORDER_DIR, WORK as ORDER_CACHE, gate
from ...r02_tuning.run import setup
from ...target_guided_updates.evaluate import assess, compare, components, digest, official_scorer
from .combine import HERE, KEYS, composed


def predictions():
    previous=json.loads((graph_data.HERE/'half-results.json').read_text())
    z=setup()
    f,i,y=[z[k] for k in ('feed','it','y')]
    feed_id,t,u=[z['data'].feeds[k].to_numpy() for k in ('feed_id','timestamp','user_id')]
    allow=z['final_train'];cut=int(np.median(t[allow]))
    available=allow[t[allow]<=cut];hold=allow[t[allow]>cut]
    eligible=available[~np.isin(u[available],np.unique(u[hold][u[hold]>0]))]
    assert (len(eligible),len(hold))==(3769,3756) and t[eligible].max()<t[hold].min()
    assert not np.intersect1d(u[eligible][u[eligible]>0],u[hold]).size
    for name,ix in [('training_ids_sha256',eligible),('hold_ids_sha256',hold)]:
        assert graph_data.digest(feed_id[ix].astype('<i8').tobytes())==previous['split'][name]
    fit=np.isin(f,feed_id[eligible]);test=np.isin(f,feed_id[hold])
    assert not np.any(fit&test)
    st,n=components(f);assert fit[st].sum()==3769 and test[st].sum()==3756
    initial={s:graph_data.cache(z,s)[z['src']] for s in SEEDS}
    mean=np.mean(list(initial.values()),axis=0,dtype='f8')
    ranks=np.mean([ordinal(f,i,v) for v in initial.values()],axis=0)
    anchor=centered(map_to_archive(ordinal(f,i,ranks),mean,f,i),st,n)
    path='/tmp/avito-choice-expert/validation-predictions-equal-42-666.parquet'
    p=pl.read_parquet(path)
    truth=z['raw'].select(*KEYS,'target')
    assert p.select(*KEYS,'target').cast(truth.schema).equals(truth)
    personal=p['direct'].to_numpy().astype(float)-p['intrinsic'].to_numpy().astype(float)
    choice,cw=calibration(anchor,personal,y,f,fit,st,n)
    keys,old,recent=arrays('val')
    assert keys.cast(truth.select(KEYS).schema).equals(truth.select(KEYS))
    base,gw=calibrate_witnesses(choice,[old,recent],y,fit,f)
    for group,new in [('choice',cw),('co_visits',gw)]:
        for k,value in new.items():
            np.testing.assert_allclose(value,previous['first_half_calibration'][group][k],atol=1e-10,rtol=0)
    ok=pl.read_parquet(ORDER_CACHE/'val-keys.parquet')
    assert ok.select(KEYS).cast(keys.schema).equals(keys)
    with np.load(ORDER_CACHE/'val-scores.npz',allow_pickle=False) as stored:
        shift=stored['real_random']-stored['real_logged']
    calibrated,ow=calibration(base.astype(float),shift,y,f,fit,st,n)
    order=gate(base,shift,st,n,ow)
    long=np.repeat(n>=120,n)
    np.testing.assert_array_equal(calibrated[long].view('u4'),order[long].view('u4'))
    ff,ii,yy=f[test],i[test],y[test]
    v=base[test];o=order[test];gate_mask=long[test]
    src={}
    scores={'base':v,'order':o}
    for arm in ARMS:
        mapped=[]
        for seed in SEEDS:
            path=graph_data.WORK/f'half-pred-{seed}-{arm}.npy'
            raw=np.load(path,allow_pickle=False);src[path.name]=digest(path)
            assert raw.shape==v.shape and np.isfinite(raw).all()
            prior=initial[seed][test]
            mapped.append((map_to_archive(raw,prior,ff,ii).astype(float)-prior)/3)
        graph=(v.astype(float)+sum(mapped)).astype('f4')
        g=v.copy();g[gate_mask]=graph[gate_mask]
        scores['graph_'+arm]=g
        scores['joint_'+arm]=composed(v,g,o,gate_mask,ow['base'])
    for x in scores.values():
        np.testing.assert_array_equal(v[~gate_mask].view('u4'),x[~gate_mask].view('u4'))
    return dict(f=f,i=i,y=y,fit=fit,test=test,base=base,scores=scores,gate_mask=gate_mask,
                previous=previous,cw=cw,gw=gw,ow=ow,src=src)


def main():
    replay=predictions()
    previous,cw,gw,ow,src=(replay[k] for k in ('previous','cw','gw','ow','src'))
    test=replay['test']
    ff,ii,yy=(replay[k][test] for k in ('f','i','y'))
    scores,gate_mask=replay['scores'],replay['gate_mask']
    v=scores['base']
    judge=official_scorer();result={}
    for name,m in [('all',np.ones(len(v),bool)),('long',gate_mask)]:
        ref={k:assess(x[m],ff[m],ii[m],yy[m],judge) for k,x in scores.items()}
        official={k:float(s['ndcg'].mean()) for k,s in ref.items()}
        def dif(k,r):return compare(ref[k],ref[r],yy[m])
        comparisons={k:dif('joint_real',k) for k in ref if k!='joint_real'}
        pure={k:dif('graph_real','graph_'+k) for k in ('zero','shuffled')}
        expected={k:previous['surrogate_replace']['real_to_'+k]['delta' if name=='long' else 'length_gate_delta_over_all_feeds'] for k in pure}
        for k in expected:np.testing.assert_allclose(expected[k],pure[k]['delta'],atol=1e-10,rtol=0)
        result[name]=dict(feeds=len(ref['base']['ndcg']),rows=int(m.sum()),ndcg=official,joint_real_vs=comparisons,
                          graph_real_vs=pure,previous_graph_deltas=expected)
    receipt=dict(split=previous['split'],first_half_coefficients={'personal_choice':cw,'co_visits':gw,'order':ow},
       archived_submission_order_coefficients_for_comparison=json.loads((ORDER_DIR/'submission.json').read_text())['weights'],
       graph_checkpoints_retrained=False,raw_prediction_digests=src,order_source_model_digest=digest(ORDER_CACHE/'real.cbm'),
       order_scores_digest=digest(ORDER_CACHE/'val-scores.npz'),short_rows_bit_identical=int((~gate_mask).sum()),
       reference='Earlier, disjoint known buyers for this chronological replay with a production-checkpoint surrogate; different from the deployed validation anchor.',
       held=result)
    (HERE/'earlier.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    for k,r in result.items():print(k,r['ndcg'],{name:v['delta'] for name,v in r['joint_real_vs'].items()},flush=True)


if __name__=='__main__':main()

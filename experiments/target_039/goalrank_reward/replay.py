import json

import numpy as np
import polars as pl
from scipy.special import softmax

import measure as pilot

folder=pilot.OUT
report=json.loads((folder/'report.json').read_text())
assert report['protocol_sha256']==pilot.digest(pilot.PROTOCOL)
assert report['p_anchor_sha256']==pilot.digest(pilot.P_ANCHOR)
assert report['source_tree_scores_sha256']==pilot.digest(pilot.TREES)
raw,meta,(starts,counts),_features,width,valid,prefix,_anchor,full_rank,base_order,extra,fit=pilot.load_inputs()
group,active=pilot.construct_groups(raw,prefix,width,extra)
feed,item,target=(raw[k].to_numpy() for k in (*pilot.KEYS,'target'))
sample=np.flatnonzero(fit)[np.linspace(0,int(fit.sum())-1,64,dtype=int)]
true_ids,q,hard,_=pilot.fit_reward(target,sample,starts,counts,prefix,width,base_order,group,active)
where={int(idx):i for i,idx in enumerate(true_ids)}
for idx in sample:
    slot=slice(starts[idx],starts[idx]+counts[idx])
    original=full_rank[slot].copy()
    head=prefix[idx,:width[idx]]-starts[idx]
    score=[]
    for action in group[idx, active[idx]]:
        reassign=original.copy()
        reassign[head[action[:width[idx]]]]=original[head]
        score.append(pilot.per_feed_ndcg(feed[slot],target[slot],reassign)[1][0])
    score=np.asarray(score)
    sigma=score.std()
    if sigma<=1e-12:
        assert int(idx) not in where
    else:
        j=where[int(idx)]
        np.testing.assert_allclose(softmax((score-score.mean())/sigma),q[j,active[idx]],atol=3e-8,rtol=0)
        best=np.isclose(score,score.max(),rtol=0,atol=1e-12)
        np.testing.assert_allclose(best/best.sum(),hard[j,active[idx]],atol=1e-8,rtol=0)

path=folder/'held-ranking.parquet'
assert report['held_ranking_sha256']==pilot.digest(path)
forecast=pl.read_parquet(path)
rows=np.repeat(~fit,counts)
expected=raw.filter(pl.Series(rows))
assert expected.height==662210 and forecast.select(*pilot.KEYS,'target').equals(expected)
result,check=pilot.assess(raw,meta,fit,counts,full_rank,{name:forecast[name].to_numpy() for name in pilot.ARMS})
assert result.equals(forecast) and check==report['validation']
for arm in pilot.ARMS:
    ranks=np.empty_like(full_rank)
    ranks[rows]=forecast[arm].to_numpy()
    top_moves=0
    nonidentity=0
    for idx in np.flatnonzero(~fit):
        prefix_rows=prefix[idx,:width[idx]]
        slot=slice(starts[idx],starts[idx]+counts[idx])
        tail=base_order[starts[idx]+width[idx]:starts[idx]+counts[idx]]
        assert np.array_equal(ranks[tail],full_rank[tail])
        order=np.argsort(-ranks[prefix_rows],kind='stable')
        assert any(np.array_equal(a[:width[idx]],order) for a in group[idx,active[idx]])
        assert np.array_equal(np.sort(ranks[slot]),np.sort(full_rank[slot]))
        nonidentity+=int(np.any(order!=np.arange(width[idx])))
        top_moves+=int(order[0]!=0)
    assert report['held_decisions'][arm]==dict(nonidentity=nonidentity,top1_changed=top_moves)
print('Exact competition rewards reproduced on 64 fit groups; all allowed actions, held keys, and paired intervals verified.')

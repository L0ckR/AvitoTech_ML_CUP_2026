"""Chronological replication, training and calibrating without the second half."""
import json
import numpy as np
import polars as pl
import torch

from experiments.neural_fulltrain_20261117.compare import ordinal
from ..backbone_transfer_v2.oracle import permuted_groups
from ..r02_tuning.run import schedule, write
from ..choice_expert.evaluate import components, centered, calibration
from ..cross_category_audience.evaluate import combine
from .data import val, cache, digest, HERE, WORK, ANCHOR
from .evaluate import details, map_to_archive
from .run import train, predict, SEEDS, ARMS


def main(score_only=False):
    z = val()
    data = z['data']
    f, it, y = (z[k] for k in ('feed', 'it', 'y'))
    start, sizes = components(f)
    feed_id, t, user = (data.feeds[k].to_numpy() for k in ('feed_id', 'timestamp', 'user_id'))
    allowed = z['final_train']
    cutoff = int(np.median(t[allowed]))
    available, hold = allowed[t[allowed] <= cutoff], allowed[t[allowed] > cutoff]
    eligible = available[~np.isin(user[available], np.unique(user[hold][user[hold] > 0]))]
    assert t[eligible].max() < t[hold].min()
    assert not np.intersect1d(user[eligible][user[eligible]>0],user[hold]).size
    ftrain, fhold = np.isin(f,feed_id[eligible]), np.isin(f,feed_id[hold])
    assert not np.any(fhold & ftrain)
    assert ftrain[start].sum() == len(eligible) and fhold[start].sum() == len(hold)
    production = {s:cache(z,s)[z['src']] for s in SEEDS}
    rawmean = np.mean(list(production.values()),axis=0,dtype='f8')
    shuffled = permuted_groups(z['actual'],rawmean,f,it,start,sizes)
    native = np.zeros(len(f),'i8')
    native[z['src']] = shuffled
    z['group']['shuffled'] = torch.from_numpy(native)
    assert np.array_equal(z['group']['shuffled'].numpy()[z['src']],shuffled)

    audit = {'cutoff_inclusive':cutoff,'train_min_max':t[eligible][[t[eligible].argmin(),t[eligible].argmax()]].astype(int).tolist(),
             'held_min_max':[int(t[hold].min()),int(t[hold].max())],'raw_first':len(available),'train':len(eligible),'held':len(hold),
             'known_user_overlap':0,'training_ids_sha256':digest(feed_id[eligible].astype('<i8').tobytes()),
             'hold_ids_sha256':digest(feed_id[hold].astype('<i8').tobytes()),'sham_changed_rows_in_hold':int((shuffled[fhold]!=z['actual'][fhold]).sum())}
    raw = {arm:{} for arm in ARMS}
    receipts = {}
    previous=json.loads((HERE/'half-results.json').read_text()) if score_only else None
    if previous:
        assert previous['split']==audit
    for seed in SEEDS:
        p = torch.load(ANCHOR.parent.parent/f'seed-{seed}/pretrained.pt',map_location='cpu',weights_only=True)
        assert p['normalization']==z['p']['normalization']
        plan = schedule(data,eligible,int(np.ceil(2*len(eligible)/32)),seed=seed)
        assert np.array_equal(np.unique(plan),np.sort(eligible))
        for arm in ARMS:
            if previous:
                raw[arm][seed]=np.load(WORK/f'half-pred-{seed}-{arm}.npy')
                receipts[f'{seed}_{arm}']=previous['train'][f'{seed}_{arm}']
                assert receipts[f'{seed}_{arm}']['order_sha256']==digest(feed_id[plan.ravel()].astype('<i8').tobytes())
                continue
            model,info = train(z,p,seed,arm,plan,embedding_lr=1e-3,prefix='half-')
            score = predict(z,model,hold,arm,'cuda')
            assert np.array_equal(np.isfinite(score),fhold)
            raw[arm][seed] = score[fhold]
            np.save(WORK/f'half-pred-{seed}-{arm}.npy',score[fhold])
            del model
            receipts[f'{seed}_{arm}'] = info
            print('half',seed,arm,info['steps'],info['seconds'],flush=True)
        assert len({receipts[f'{seed}_{a}']['order_sha256'] for a in ARMS})==1

    # This reference comes directly from the production checkpoints; it does not use old OOF scores.
    ranks = np.mean([ordinal(f,it,x) for x in production.values()],axis=0)
    anchor = centered(map_to_archive(ordinal(f,it,ranks),rawmean,f,it),start,sizes)
    file=pl.read_parquet('/tmp/avito-choice-expert/validation-predictions-equal-42-666.parquet')
    keys=['feed_id','item_id','target']
    assert file.select(keys).cast(z['raw'].select(keys).schema).equals(z['raw'].select(keys))
    choice_prior = file['direct'].to_numpy().astype(float) - file['intrinsic'].to_numpy().astype(float)
    choice,wp = calibration(anchor,choice_prior,y,f,ftrain,start,sizes)
    real = z['actual']
    base,wg = combine(choice,[real%2>0,real>=2],y,ftrain,f)
    f,it,y,support,b = f[fhold],it[fhold],y[fhold],real[fhold]>0,base[fhold]
    st,sz = components(f)
    long = np.repeat(sz>=120,sz)
    assert np.sum(long[st])>0
    native = {arm:ordinal(f,it,np.mean([ordinal(f,it,raw[arm][s]) for s in SEEDS],axis=0)) for arm in ARMS}
    replacement = {}
    for arm in ARMS:
        delta = sum((map_to_archive(raw[arm][s],production[s][fhold],f,it).astype(float)-production[s][fhold])/3 for s in SEEDS)
        replacement[arm] = (b.astype(float)+delta).astype('f4')
    def summarize(scores):
        out={}
        for a,ref in [('real','zero'),('real','shuffled'),('shuffled','zero')]+([('real','production'),('zero','production'),('shuffled','production')] if 'production' in scores else []):
            v=details(scores[a][long],scores[ref][long],f[long],it[long],y[long],support[long])
            v['length_gate_delta_over_all_feeds']=float(v['delta']*(sz>=120).mean())
            out[f'{a}_to_{ref}']=v
        return out
    before = ordinal(f,it,ranks[fhold])
    result=dict(split=audit,train=receipts,held_long=int((sz>=120).sum()),held_rows=len(f),held_long_rows=int(long.sum()),
                first_half_calibration={'choice':wp,'co_visits':wg},
                native=summarize({**native,'production':before}),surrogate_replace=summarize({**replacement,'production':b}))
    for s in SEEDS:
        tag=f'native_seed_{s}'
        result[tag]=summarize({a:raw[a][s] for a in ARMS})
    write(HERE/'half-results.json',result)
    print([(k,[(a,r['ndcg'],r['delta']) for a,r in v.items() if a.startswith('real_to')]) for k,v in result.items() if k in ('native','surrogate_replace')],flush=True)

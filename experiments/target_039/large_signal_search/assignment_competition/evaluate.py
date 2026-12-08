"""Held-out observed choices plus full competition NDCG of a frozen correction to the Public scorer."""
import argparse
import json
import numpy as np
import polars as pl

from .stage import HERE, WORK, SOURCE
from ..witness_choice.learn import seed_fit, STATIC
from ..choice_expert.evaluate import components, FIT_END, TUNE_END
from ..organic_choices.evaluate import baselines
from ..exact_covisits.recent.release import apply, arrays, HERE as COV, depths
from ..cross_category_audience.evaluate import combine
from ..all_shards_boost.evaluate import measure
from ..revisit_duels.evaluate import movement


def prep(split):
    d = pl.read_parquet(SOURCE/split/'rows.parquet')
    x = np.load(WORK/(split+'.npy'), mmap_mode='r')
    assert np.isfinite(x).all() and len(d) == len(x)
    return d, x


def pairs(d):
    rng = np.random.default_rng(864032)
    y,p,c,i,f,t = [d[k].to_numpy() for k in ['target','pos','category_id','item_id','feed_id','timestamp']]
    starts, counts = components(f)
    cut = int(np.sort(t[starts])[len(counts)*2//3])
    rows, group, trialtime, weight = [], [], [], []
    for s, n in zip(starts,counts):
        rr = np.arange(s,s+n)
        hits = rr[(i[rr]>0)&(y[rr]>0)]
        misses = rr[(i[rr]>0)&(y[rr]==0)]
        for hit in hits:
            dist = np.abs(p[misses]-p[hit])
            eligible = misses[(dist>0)&(dist<=5)&(c[hit]==c[misses])&(i[misses]!=i[hit])]
            if len(eligible) == 0:
                continue
            chosen = rng.choice(eligible, min(3,len(eligible)), replace=False)
            rows.extend([hit,*chosen])
            group.append(1+len(chosen))
            trialtime.append(t[s])
            weight.append(1/len(hits))
    return np.array(rows), np.array(group), np.array(weight), np.array(trialtime)<cut, cut


def learn():
    d,x = prep('production')
    val,v = prep('val')
    rows, group, weight, train, cut = pairs(d)
    trainrow = np.repeat(train, group)
    validrows = rows[~trainrow]
    yr = d['target'].to_numpy()[rows]
    assert np.all(yr[np.r_[0,group.cumsum()[:-1]]]==1) and yr.sum()==len(group)
    gg = group[~train]
    first = np.repeat(np.r_[0,gg.cumsum()[:-1]], gg)
    rest = np.flatnonzero(np.arange(len(first)) != first)
    weights = np.repeat(weight[~train]/(gg-1), gg)[rest]
    stats = dict(train_groups=int(train.sum()), hold_groups=int((~train).sum()),
                 train_pairs=int((group[train]-1).sum()), hold_pairs=len(rest), cutoff=cut,
                 train_feeds=int(d['feed_id'][rows[trainrow]].n_unique()),
                 hold_feeds=int(d['feed_id'][validrows].n_unique()), accuracy={})
    predicted = {}
    def accuracy(score):
        gap = score[first[rest]] - score[rest]
        return float(np.average((gap>0)+.5*(gap==0),weights=weights))
    for name in ['independent','assigned','shuffled']:
        cols = {'independent': [], 'assigned': [4,5], 'shuffled':[6,7]}[name]
        def matrix(frame, extra, idx):
            return np.column_stack((frame.select(STATIC)[idx].to_numpy().astype('f4'),
                                    extra[idx][:,[0,1,2,3,*cols]]))
        train_x = matrix(d,x,rows[trainrow])
        model = seed_fit(train_x,yr[trainrow],group[train],np.repeat(weight[train],group[train]))
        score = model.predict(matrix(d,x,validrows),num_threads=3)
        stats['accuracy'][name] = accuracy(score)
        predicted[name] = model.predict(matrix(val,v,np.arange(len(val))),num_threads=3).astype('f4')
        print(name,stats['accuracy'][name],flush=True)
    np.savez(WORK/'predictions.npz',**predicted)
    (HERE/'source.json').write_text(json.dumps(stats,indent=2)+'\n')


def official(learned):
    d,fit,_,archive,_ = baselines()
    f,i,y,t = [d[k].to_numpy() for k in ('feed_id','item_id','target','timestamp')]
    k, old, recent = arrays('val')
    assert d.select('feed_id','item_id').equals(k.cast(d.select('feed_id','item_id').schema))
    base = apply(archive['choice_release'],old,recent,f,json.loads((COV/'submission.json').read_text())['calibration'])
    source,x = prep('val')
    keys = ['feed_id','item_id','target']
    assert d.select(keys).equals(source.select(keys).cast(d.select(keys).schema))
    if learned:
        with np.load(WORK/'predictions.npz') as z:
            inp = {'independent':[z['independent']], 'assigned':[z['assigned']],
                   'shuffled':[z['shuffled']], 'assigned_residual':[z['assigned']-z['independent']],
                   'shuffled_residual':[z['shuffled']-z['independent']]}
    else:
        common = [x[:,k] for k in range(4)]
        inp = {'independent':common,'assigned':[*common,x[:,4],x[:,5]],'shuffled':[*common,x[:,6],x[:,7]]}
    scores,coef={},{}
    for name, extra in inp.items():
        scores[name],coef[name] = combine(base.astype(float),extra,y,fit,f)
    waves = measure(d,base,scores)
    # Pair eligibility is fixed by logits and item ID; ties cannot depend on outcomes.
    rank=depths(base,f,i,np.zeros_like(y))
    for wave, mask in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        row=waves[wave]
        row['paired'] = {a+'_vs_'+b:movement(scores[a],scores[b],f,i,y,mask) for a,b in
                         [('assigned','independent'),('assigned','shuffled')]}
        row['movement_to_incumbent']=movement(scores['assigned'],base,f,i,y,mask)
        row['direct_choices'] = direct_choices(mask,f,i,y,rank,source['category_id'].to_numpy(),base,scores,x)
        print(wave,{k:round(v['delta'],7) for k,v in row['scores'].items()},flush=True)
    (HERE/('learned.json' if learned else 'direct.json')).write_text(json.dumps(dict(waves=waves,weights=coef),indent=2,allow_nan=False)+'\n')


def direct_choices(mask, f, i, y, rank, cat, base, scores, x):
    starts, n = components(f)
    pairs=[]
    for s, sz in zip(starts[mask[starts]],n[mask[starts]]):
        rr=np.arange(s,s+sz)
        pos=rr[y[rr]>0]
        neg=rr[y[rr]==0]
        options=[]
        for a in pos:
            close=neg[(cat[neg]==cat[a])&(abs(rank[neg]-rank[a])<=5)&(i[neg]!=i[a])]
            if len(close):
                b=close[np.lexsort((i[close],abs(base[a]-base[close])))[0]]
                options.append((abs(float(base[a])-float(base[b])),min(i[a],i[b]),max(i[a],i[b]),a,b))
        if options:
            pairs.append(min(options)[-2:])
    a,b=np.asarray(pairs).T
    def accuracy(z,mask):
        diff=z[a[mask]]-z[b[mask]]
        return float(np.mean((diff>0)+.5*(diff==0))) if len(diff) else None
    both=(x[a,0]>0)&(x[b,0]>0)
    out={}
    for k,selection in [('all',np.ones(len(a),bool)),('both_have_match',both)]:
        out[k]=dict(pairs=int(selection.sum()),accuracy={name:accuracy(v,selection) for name,v in {'incumbent':base,**scores}.items()})
    return out


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('task',choices=['direct','train','learned'])
    task=cli.parse_args().task
    if task=='train':
        learn()
    else:
        official(task=='learned')

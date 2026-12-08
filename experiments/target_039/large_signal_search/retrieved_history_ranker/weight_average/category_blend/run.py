"""Calibrate graph shares for category slots and items separately, then score the frozen choice."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import polars as pl

from . import input as inputs
from ... import evaluate as ev

HERE = Path(__file__).resolve().parent
GRID = tuple(i / 8 for i in range(9))
N_BOOT = 10_000


def freeze(path, record):
    if path.exists():
        if json.loads(path.read_text()) != record:
            raise ValueError(f'Different results at immutable path {path}')
        return
    ev.write_report(path, record)


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).view('u1')).hexdigest()


class Blend:
    def __init__(self, d, parent, graph, issued, cats):
        self.f, self.i, self.c = d['f'], d['i'], cats
        self.parent, self.graph = parent, graph
        self.zp, self.zg = (ev.standardized(a, d['off']) for a in (parent,graph))
        self.scores = {}
        self.slots = {}
        self.issued = issued
        if not np.array_equal(self.global_scores(.5).view('u4'), issued.view('u4')):
            raise ValueError('Equal graph/parent blend failed bitwise identity')
        if any(len(x) != len(self.i) for x in (self.f,self.c,parent,graph,issued)):
            raise ValueError('Mismatched dimensions')

    def global_scores(self, share):
        if share not in self.scores:
            self.scores[share] = ev.mixture(self.parent,self.graph,self.zp,self.zg,share)
        return self.scores[share]

    def predict(self, category, item, *, materialize=False):
        slot = self.global_scores(category)
        if category == item and not materialize:
            return slot
        if category not in self.slots:
            self.slots[category] = np.lexsort((self.i, -slot, self.c, self.f))
        desired = np.lexsort((self.i, -slot, -self.global_scores(item), self.c, self.f))
        out = np.empty_like(slot)
        out[desired] = slot[self.slots[category]]
        return out


def choice(table):
    def key(r):
        c,i = r['category'],r['item']
        return (-r['ndcg'], c != i, abs(c-.5)+abs(i-.5), c, i)
    return min(table,key=key)


def calibrate():
    d,parent,graph,issued,cats = inputs.load_cal()
    if len(d['off']) != 2525 or d['fit_train_feeds'] != 3769:
        raise ValueError('Invalid nested calibration')
    b = Blend(d,parent,graph,issued,cats)
    table=[]
    for c in GRID:
        for i in GRID:
            scores = b.predict(c,i)
            ndcg = ev.assess(scores,d['f'],d['i'],d['y'])['ndcg']
            table.append(dict(category=c,item=i,ndcg=float(ndcg.mean())))
    pair,one = choice(table),choice([r for r in table if r['category']==r['item']])
    helper = ev.official_scorer()
    for c,i,ref in ((pair['category'],pair['item'],pair['ndcg']),(one['category'],one['category'],one['ndcg']),(.5,.5,None)):
        measured = ev.assess(b.predict(c,i),d['f'],d['i'],d['y'],helper)['ndcg'].mean()
        if ref is not None:
            np.testing.assert_allclose(ref,measured,atol=1e-12,rtol=0)
    card=dict(protocol_sha=ev.sha(HERE/'protocol.md'),fit_feeds=3769,cal_feeds=len(d['off'])-1,
              cal_candidates=len(parent),grid=list(GRID),two=pair,one=one,full_calibration=table,
              calibration_score_sha={k:digest(v) for k,v in dict(parent=parent,graph=graph,issued=issued,categories=cats).items()})
    freeze(HERE/'selection.json',card)
    print('frozen',pair,one,flush=True)


def compare(refs, target, y, buyers, seed):
    # The estimand is still a feed mean. All feeds of a sampled known buyer move together.
    unique,g = np.unique(buyers,return_inverse=True)
    sizes = np.bincount(g)
    keys = list(refs)
    delta = np.stack([target['ndcg']-refs[k]['ndcg'] for k in keys],axis=1)
    group_d = np.stack([np.bincount(g,weights=d) for d in delta.T],axis=1)
    mean = delta.mean(0)
    boot = np.empty((N_BOOT,len(keys)))
    null = np.empty_like(boot)
    rng = np.random.default_rng(seed)
    for lo in range(0,N_BOOT,128):
        m = min(128,N_BOOT-lo)
        ids = rng.integers(len(unique),size=(m,len(unique)))
        denom = sizes[ids].sum(1)[:,None]
        boot[lo:lo+m] = group_d[ids].sum(1)/denom
        null[lo:lo+m] = boot[lo:lo+m]-mean
    out={}
    for j,k in enumerate(keys):
        r=refs[k]
        counts=ev.compare(target,r,y)
        q=np.quantile(boot[:,j],[.025,.975])
        out[k]=dict(ndcg=float(r['ndcg'].mean()),delta=float(mean[j]),ci95=q.tolist(),
                    p_one_sided=float((1+np.count_nonzero(null[:,j]>=mean[j]))/(N_BOOT+1)),
                    top1_helped=counts['top1_helped'],top1_hurt=counts['top1_hurt'],top1_changed=counts['top1_changed'])
    return out


def holm(p):
    ix=np.argsort(p,kind='stable')
    adjusted=np.empty(len(p))
    adjusted[ix]=np.maximum.accumulate(np.minimum(1.,np.asarray(p)[ix]*np.arange(len(p),0,-1)))
    return adjusted.tolist()


def write_candidate(meta, scores):
    from evaluate import write_submission
    template=pl.read_parquet(ev.TEMPLATE)
    ordered=meta['template_order']
    if not np.array_equal(template['feed_id'].to_numpy(),meta['f'][ordered]) or not np.array_equal(template['item_id'].to_numpy(),meta['i'][ordered]):
        raise ValueError('Sample key order changed')
    table=template.select(ev.KEY).with_columns(pl.Series('score',scores[ordered],dtype=pl.Float32))
    path=HERE/'submission-category-swa512.parquet'
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        temp=Path(tmp)/'candidate.parquet'
        write_submission(table,ev.TEMPLATE,temp)
        saved=pl.read_parquet(temp)
        if not saved.equals(table) or saved.schema!=template.schema:
            raise ValueError('Saved parquet failed readback')
        if path.exists():
            if ev.sha(path)!=ev.sha(temp):
                raise ValueError('Different candidate already saved')
        else:
            os.link(temp,path)
    return dict(path=str(path),sha256=ev.sha(path),feeds=len(meta['off'])-1,rows=len(table))


def evaluate():
    path=HERE/'selection.json'
    frozen=json.loads(path.read_text())
    if (frozen['protocol_sha']!=ev.sha(HERE/'protocol.md') or frozen['two']!=choice(frozen['full_calibration'])
        or frozen['one']!=choice([r for r in frozen['full_calibration'] if r['category']==r['item']])):
        raise ValueError('Invalid weight selection receipt')
    d,parent,graph,issued,cats=inputs.load_val()
    b=Blend(d,parent,graph,issued,cats)
    p,q=frozen['two'],frozen['one']
    methods=dict(two=b.predict(p['category'],p['item']),fixed=issued,global_weight=b.global_scores(q['item']),public_parent=parent)
    judge=ev.official_scorer()
    fid=d['f'][d['off'][:-1]]
    with np.load(ev.kernel.VAL) as native:
        np.testing.assert_array_equal(native['feed'],fid)
        uid=native['uid'].astype('i8')
    buyers=np.where(uid>0,uid,-np.arange(1,len(fid)+1))
    waves={}
    for name,rs in (('early',7311),('late',7312)):
        group=d[name]
        keep=np.repeat(group,np.diff(d['off']))
        feed,item,y=(d[k][keep] for k in ('f','i','y'))
        ranks={k:ev.assess(v[keep],feed,item,y,judge) for k,v in methods.items()}
        result=compare({k:v for k,v in ranks.items() if k!='two'},ranks['two'],y,buyers[group],rs)
        waves[name]=dict(feeds=int(sum(group)),clusters=len(np.unique(buyers[group])),rows=len(feed),two_ndcg=float(ranks['two']['ndcg'].mean()),versus=result)
    pairs=[waves[w]['versus'][method] for w in ('early','late') for method in ('fixed','global_weight')]
    for entry,adj in zip(pairs,holm([r['p_one_sided'] for r in pairs]),strict=True):
        entry['p_holm']=adj
    point_gate=all(r['delta']>0 for wave in waves.values() for r in wave['versus'].values())
    release=point_gate and all(r['p_holm']<=.05 for r in pairs)
    del d, b, cats, methods, parent, graph, issued
    meta,parent,graph,issued,cats=inputs.load_test()
    b=Blend(meta,parent,graph,issued,cats)
    n=len(issued)
    if n!=2_904_806 or len(meta['off'])!=28_596:
        raise ValueError('Incomplete test menu')
    test=dict(rows=n,feeds=len(meta['off'])-1,fixed_half_mismatches=int(np.count_nonzero(b.predict(.5,.5,materialize=True).view('u4')!=issued.view('u4'))))
    if test['fixed_half_mismatches']:
        raise ValueError('Physical assignment of tied slots changed the released submission')
    if release:
        test['candidate']=write_candidate(meta,b.predict(p['category'],p['item']))
    result=dict(weights=dict(two=p,global_weight=q),protocol_sha=ev.sha(HERE/'protocol.md'),selection_sha=ev.sha(path),
                public_score_of_parent=ev.PUBLIC,waves=waves,positive_everywhere=point_gate,release=release,test=test,
                limitation='Both external waves were already used to discover the hypothesis.')
    freeze(HERE/'results.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['calibrate','evaluate'])
    args=ap.parse_args()
    (calibrate if args.stage=='calibrate' else evaluate)()

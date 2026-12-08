"""Preserve category slots in each slate, including mixed-category ties of the incumbent."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from evaluate import write_submission
from ..evaluate import (FIT_END, TUNE_END, GRID, KEYS, RAW, WORK, HERE as PARENT,
                        TEMPLATE, INCUMBENT, PUBLIC_DIR, assess, compare, digest,
                        load_scores, merge, official_scorer, inputs, save)
from ....target_guided_updates.evaluate import per_feed_ndcg


HERE = PARENT/'stability'
DATA = WORK/'stability'


class CategorySlots:
    def __init__(self, f, i, cat, base):
        self.f = f
        self.i = i
        self.cat = cat
        self.base = base
        # A tie shared by categories occupies a fixed block under the label-dependent judge.
        order = np.lexsort((cat,base,f))
        div = np.r_[True, (f[order][1:] != f[order][:-1]) | (base[order][1:] != base[order][:-1])]
        first = np.flatnonzero(div)
        count = np.diff(np.r_[first,len(order)])
        mixed = cat[order[first]] != cat[order[first+count-1]]
        self.locked = np.empty(len(f),'?')
        self.locked[order] = np.repeat(mixed,count)
        self.take = np.flatnonzero(~self.locked)
        active = self.take
        self.sorted_slot = active[np.lexsort((i[active], -base[active], cat[active], f[active]))]
        self.values = base[self.sorted_slot]

    def rank(self, signal, alpha):
        if alpha == 0:
            return self.base
        active = self.take
        preference = merge(self.base[active], signal[active], alpha)
        assigned = active[np.lexsort((self.i[active], -preference, self.cat[active], self.f[active]))]
        out = self.base.copy()
        out[assigned] = self.values
        return out

    def verify(self, values, y=None):
        order = np.lexsort((self.i, -values, self.cat, self.f))
        ref = np.lexsort((self.i, -self.base, self.cat, self.f))
        np.testing.assert_array_equal(values[order], self.base[ref])
        np.testing.assert_array_equal(values[self.locked], self.base[self.locked])
        tie = np.zeros(len(self.f),'i1') if y is None else y
        old = np.lexsort((self.i,tie,-self.base,self.f))
        new = np.lexsort((self.i,tie,-values,self.f))
        np.testing.assert_array_equal(self.cat[old],self.cat[new])


def cats(split, required):
    folder = RAW if split == 'val' else TEMPLATE.parent/'impressions'
    frame = (pl.scan_parquet(str(folder/'*.parquet')).select(*KEYS,'category_id')
             .explode('item_id','category_id').sort(KEYS).collect())
    assert frame.select(KEYS).cast(required.schema).equals(required)
    return frame['category_id'].to_numpy()


def local_fit(slots, y, fields, scale, judge):
    out = {}
    for name,z in fields.items():
        signal = z/max(scale,1e-8)
        curve = [float(per_feed_ndcg(slots.f,y,slots.rank(signal,alpha))[1].mean()) for alpha in GRID]
        best = int(np.argmax(curve)); alpha=GRID[best]
        score = slots.rank(signal,alpha)
        slots.verify(score,y)
        gold = assess(score,slots.f,slots.i,y,judge)['ndcg'].mean()
        np.testing.assert_allclose(gold, curve[best],rtol=0,atol=1e-12)
        out[name] = dict(weight=alpha,ndcg_grid=curve,official_ndcg=float(gold))
    return out


def evaluate():
    d, prev = inputs()
    f, i, t, b, y, cal = [d[k] for k in ('f','i','t','b','y','prior')]
    path = DATA/'values-val.parquet'
    keys = pl.DataFrame(dict(feed_id=f,item_id=i))
    fields,n = load_scores(path,keys)
    cat = cats('val',keys)
    continuous=json.loads((HERE/'official-results.json').read_text())
    assert continuous['score_file_sha256'] == digest(path)
    scale=float(np.sqrt(np.square(fields['personal'][cal & (n>0)]).mean()))
    np.testing.assert_allclose(scale,continuous['calibration']['real_rms'],rtol=0,atol=1e-12)
    judge=official_scorer()
    train=CategorySlots(f[cal],i[cal],cat[cal],b[cal])
    coef=local_fit(train,y[cal],{k:v[cal] for k,v in fields.items()},scale,judge)
    out=dict(scores_sha256=digest(path),incumbent_validation_digest=prev['prior_sha256'],
             stable_evaluation_sha256=digest(HERE/'official-results.json'),scale=scale,grid=GRID,
             calibration=coef,calibration_locked_rows=int(train.locked.sum()), waves={})
    for wave,m in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,cc,bb,yy=f[m],i[m],cat[m],b[m],y[m]
        local=CategorySlots(ff,ii,cc,bb)
        stats={'base':assess(bb,ff,ii,yy,judge)}
        for name,z in fields.items():
            signal=z[m]/max(scale,1e-8)
            choices={name:coef[name]['weight']}
            if name!='personal': choices[name+'_fixed']=coef['personal']['weight']
            for tag,weight in choices.items():
                new=local.rank(signal,weight)
                local.verify(new,yy)
                stats[tag]=assess(new,ff,ii,yy,judge)
        out['waves'][wave]=dict(feeds=len(stats['base']['ndcg']),rows=len(ff),locked_rows=int(local.locked.sum()),
            ndcg={k:float(s['ndcg'].mean()) for k,s in stats.items()},
            vs_base={k:compare(s,stats['base'],yy) for k,s in stats.items() if k!='base'},
            personal_vs={k:compare(stats['personal'],s,yy) for k,s in stats.items() if k not in ('personal','base')})
        print(wave,'category',out['waves'][wave]['vs_base']['personal'],flush=True)
    save(HERE/'category-results.json',out)


def release():
    receipt=HERE/'category-results.json'
    report=json.loads(receipt.read_text())
    assert report['stable_evaluation_sha256']==digest(HERE/'official-results.json')
    assert report['scores_sha256']==digest(DATA/'values-val.parquet')
    public=json.loads((PUBLIC_DIR/'public-result.json').read_text())
    assert digest(INCUMBENT)==public['local_sha256']
    base=pl.read_parquet(INCUMBENT).sort(KEYS); key=base.select(KEYS)
    file=DATA/'values-test.parquet'
    fields,_=load_scores(file,key)
    from ..evaluate import audit_raw_scores
    replay=audit_raw_scores('test',file,DATA/'weights.npz')
    v=json.loads((HERE/'official-results.json').read_text())['raw_replay']
    assert all(v[k]==replay[k] for k in ('weights_sha256','reference_sha256'))
    anchor=base['score'].to_numpy()
    loc=CategorySlots(key['feed_id'].to_numpy(),key['item_id'].to_numpy(),cats('test',key),anchor)
    weight=report['calibration']['personal']['weight']
    out=loc.rank(fields['personal']/max(report['scale'],1e-8),weight)
    loc.verify(out)
    destination=HERE/'submission-crossed-context-category-slots.parquet'
    with TemporaryDirectory(dir=HERE) as temporary:
        path=Path(temporary)/'submission.parquet'
        write_submission(key.with_columns(pl.Series('score',out)),TEMPLATE,path)
        rows=pl.read_parquet(path); expected=pl.read_parquet(TEMPLATE)
        assert rows.schema==expected.schema and rows.select(KEYS).equals(expected.select(KEYS))
        np.testing.assert_array_equal(rows.sort(KEYS)['score'].to_numpy(),out)
        path.replace(destination)
    record=dict(sha256=digest(destination),reference_sha256=public['local_sha256'],
                input_sha256=digest(file),evaluation_sha256=digest(receipt),weight=weight,
                scale=report['scale'],rows=len(key),changed_scores=int((out!=anchor).sum()),
                locked_rows=int(loc.locked.sum()),replay=replay,submitted=False)
    save(destination.with_suffix('.json'),record)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--release',action='store_true')
    args=parser.parse_args()
    if args.release: release()
    else: evaluate()

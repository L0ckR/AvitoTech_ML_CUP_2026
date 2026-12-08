"""Cross-category rank correction with an unchanged within-category order and an official full NDCG."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from ..evaluate import GRID, KEYS, choose_pairs, witness_flags
from ..crossed_context.evaluate import CROSS, pair_stats, save
from ..crossed_context.stability.category import cats
from ...target_guided_updates.consensus.evaluate import inputs
from ...target_guided_updates.evaluate import (
    FIT_END, TUNE_END, assess, compare, components, digest, official_scorer, per_feed_ndcg,
)

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-supervised-item-identity/crossed-categories')
CONTROLS=('sham','ordinary','supply')
ARMS=('personal',*CONTROLS)
CONTRASTS=(('personal','base'), *((x,'base') for k in CONTROLS for x in (k,k+'_fixed')),
           *(('personal',x) for k in CONTROLS for x in (k,k+'_fixed')),
           *(('raw_personal','raw_'+k) for k in CONTROLS))


def dense_scores(f, values):
    """Lossless encoding of per-slate utility order and ties at submission precision."""
    st,n=components(f)
    order=np.lexsort((values,f))
    sorted_values=values[order]
    changed=np.r_[True,(f[order][1:]!=f[order][:-1]) | (sorted_values[1:]!=sorted_values[:-1])]
    rank=changed.cumsum(dtype='i4')
    rank-=np.repeat(rank[st]-1,n)
    out=np.empty(len(values),'f4')
    out[order]=rank
    return out


def combine(f,base,field,scale,alpha):
    if alpha==0:
        return base
    value=base.astype('f8') + (alpha/max(scale,1e-8))*field
    return dense_scores(f,value)


def fixed_within(f,i,cat,base,out):
    order=np.lexsort((i,base,cat,f))
    same=(f[order][1:]==f[order][:-1]) & (cat[order][1:]==cat[order][:-1])
    x,y=base[order],out[order]
    np.testing.assert_array_equal(np.sign(y[1:][same]-y[:-1][same]), np.sign(x[1:][same]-x[:-1][same]))


def read_fields(path,keys,cat,f):
    rows=pl.read_parquet(path,columns=[*KEYS,*ARMS])
    assert rows.select(KEYS).cast(keys.schema).equals(keys) and not keys.is_duplicated().any()
    assert not rows.null_count().to_numpy().any()
    order=np.lexsort((cat,f))
    same=(f[order][1:]==f[order][:-1]) & (cat[order][1:]==cat[order][:-1])
    raw={}
    for name in ARMS:
        value=rows[name].to_numpy().astype('f8')
        assert np.isfinite(value).all()
        z=value[order]
        np.testing.assert_array_equal(z[:-1][same],z[1:][same])
        raw[name]=value
    return raw


def fit(d,fields):
    f,y,b,cal=[d[k] for k in ('f','y','b','prior')]
    scale=float(np.sqrt(np.square(fields['personal'][cal]).mean()))
    assert np.isfinite(scale)
    judge=official_scorer()
    models={}
    for name,field in fields.items():
        ff,yy,bb,signal=f[cal],y[cal],b[cal],field[cal]
        curve=[float(per_feed_ndcg(ff,yy,combine(ff,bb,signal,scale,w))[1].mean()) for w in GRID]
        alpha=GRID[int(np.argmax(curve))]
        chosen=combine(ff,bb,signal,scale,alpha)
        gold=assess(chosen,ff,d['i'][cal],yy,judge)['summary']['ndcg']
        np.testing.assert_allclose(gold,max(curve),rtol=0,atol=1e-12)
        models[name]=dict(weight=alpha,ndcg_grid=curve,official_ndcg=float(gold))
    return dict(real_rms=scale,models=models)


def check_older(d,meta,fields,calib):
    with np.load(CROSS) as cache:
        assert cache['prior_hash'].item()==meta['prior_sha256']
        old,b=cache['train_mask'],cache['baseline']
        assert np.array_equal(b[~old],d['b'][~old])
    f,i,y,b=(v[old] for v in (d['f'],d['i'],d['y'],b))
    st,n=components(f)
    assert len(st)==5006 and d['t'][old].max()<d['t'][d['prior']].min()
    scores=combine(f,b,fields['personal'][old],calib['real_rms'],calib['models']['personal']['weight'])
    judge=official_scorer()
    original,new=(assess(v,f,i,y,judge) for v in (b,scores))
    return dict(feeds=len(st),baseline_sha256=digest(CROSS),delta=compare(new,original,y))


def depth_contribution(f,y,original,new):
    starts,sizes=components(f)
    positive_count=np.add.reduceat(y.astype('i4'),starts)
    weight=1/np.log2(np.arange(sizes.max())+2)
    ideal=np.r_[0.,weight.cumsum()][positive_count]
    denominator=np.repeat(ideal,sizes)
    rp=original['rank'];rn=new['rank']
    contribution=(weight[rn-1]-weight[rp-1])*y/np.maximum(1.,denominator)
    out={}
    for lo,hi in ((1,1),(2,5),(6,10),(11,30),(31,int(sizes.max()))):
        take=(y>0)&(rp>=lo)&(rp<=hi);v=contribution[take]
        out[str(lo)]=dict(positives=int(take.sum()),improved=int((v>0).sum()),degraded=int((v<0).sum()),
                          weighted_gain=float(np.maximum(v,0).sum()/len(starts)),
                          weighted_loss=float(np.minimum(v,0).sum()/len(starts)),
                          ndcg_contribution=float(v.sum()/len(starts)))
    np.testing.assert_allclose(sum(v['ndcg_contribution'] for v in out.values()),
                               np.mean(new['ndcg']-original['ndcg']),atol=1e-12,rtol=0)
    return out


def evaluate(path, output):
    d,meta=inputs()
    f,i,y,b,t,cal=(d[k] for k in ('f','i','y','b','t','prior'))
    keys=pl.DataFrame({'feed_id':f,'item_id':i})
    cat=cats('val',keys)
    flags,old,latest=witness_flags('val')
    assert flags.cast(keys.schema).equals(keys)
    state=old.astype('i4')+2*latest.astype('i4')
    raw=read_fields(path,keys,cat,f)
    st,n=components(f)
    assert cal[st].sum()==2524 and np.array_equal(np.repeat(cal[st],n),cal)
    fields={k:v-np.repeat(np.add.reduceat(v,st)/n,n) for k,v in raw.items()}
    calib=fit(d,fields);rms=calib['real_rms']
    report=dict(scores_sha256=digest(path),official_judge_sha256=meta['judge_sha256'],
                protected_base_sha256=meta['prior_sha256'],grid=GRID,checked_rows=len(f),
                calibration=calib,older_diagnostic=check_older(d,meta,fields,calib),waves={})
    judge=official_scorer()
    for wave,m in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy,bb,ct,cs=[v[m] for v in (f,i,y,b,cat,state)]
        scores={'base':bb}
        for name,field in fields.items():
            cases={name:calib['models'][name]['weight']}
            if name in CONTROLS:
                cases[name+'_fixed']=calib['models']['personal']['weight']
            for tag,alpha in cases.items():
                scores[tag]=combine(ff,bb,field[m],rms,alpha)
                fixed_within(ff,ii,ct,bb,scores[tag])
            scores['raw_'+name]=dense_scores(ff,raw[name][m])
        stats={k:assess(v,ff,ii,yy,judge) for k,v in scores.items()}
        baseline=stats['base']['ndcg']
        assert len(baseline)=={'early':2069,'late':4811}[wave]
        np.testing.assert_allclose(baseline.mean(),{
            'early':.3836177174603258,'late':.3829634213681394}[wave],rtol=0,atol=1e-12)
        pairs=choose_pairs(ff,ii,yy,bb,ct,cs,np.zeros(len(ff),'i1'),same_category=False)['all']
        row=dict(feeds=len(baseline),rows=len(ff),positives=int(yy.sum()),
                 ndcg={k:float(s['ndcg'].mean()) for k,s in stats.items()},
                 contrasts={a+'_vs_'+r:compare(stats[a],stats[r],yy) for a,r in CONTRASTS},
                 pair=pair_stats(pairs,scores,ff,ii,yy,ct,cs,same_category=False,comparisons=CONTRASTS),
                 positive_depth_contribution=depth_contribution(ff,yy,stats['base'],stats['personal']))
        report['waves'][wave]=row
        print(wave,row['pair']['feeds'],{k:row['contrasts']['personal_vs_'+k]['delta'] for k in ('base',*CONTROLS)},flush=True)
    save(output,report)
    return report


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--scores',type=Path,default=WORK/'values-val.parquet')
    cli.add_argument('--output',type=Path,default=HERE/'official-results.json')
    args=cli.parse_args();evaluate(args.scores,args.output)

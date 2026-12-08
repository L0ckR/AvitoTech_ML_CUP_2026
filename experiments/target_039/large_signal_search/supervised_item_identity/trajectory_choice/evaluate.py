"""Frozen evaluation of the chronology contrast and two source-trained controls."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from scipy.stats import rankdata

from evaluate import write_submission
from ..crossed_context.evaluate import INCUMBENT, PUBLIC_DIR, TEMPLATE, save
from ..evaluate import GRID, KEYS, fit_weight
from ...target_guided_updates.consensus.evaluate import inputs
from ...target_guided_updates.evaluate import FIT_END,TUNE_END,assess,compare,components,digest,merge,official_scorer

HERE = Path(__file__).resolve().parent
WORK = Path('/tmp/avito-supervised-item-identity/trajectory-choice')
ARMS = ('real','sham','bag')
INTERVENTIONS = ('real_order_sham4','sham_order_sham4','sham_real_order')
PRIMARY = 'order_difference'
ELIGIBLE = (PRIMARY,'raw_real','rank_real')
BASE_NDCG = dict(early=0.3836177174603258,late=0.3829634213681394)
PROTOCOL = HERE/'official-protocol.md'
RESULT = HERE/'official-results.json'


def read(path):
    return json.loads(path.read_text())


def keyed(path,keys):
    frame=pl.read_parquet(path,columns=[*KEYS,*ARMS,*INTERVENTIONS]).sort(KEYS)
    assert frame.select(KEYS).cast(keys.schema).equals(keys) and not keys.is_duplicated().any()
    assert not frame.null_count().to_numpy().any()
    vals={k:frame[k].to_numpy().astype('f8') for k in (*ARMS,*INTERVENTIONS)}
    assert all(np.isfinite(v).all() for v in vals.values())
    return vals


def mid_quantiles(values,f,st,n):
    """Centered empirical CDF midpoint, preserving exact ties even on empty-history feeds."""
    ix=np.lexsort((values,f))
    v=values[ix]
    start=np.flatnonzero(np.r_[True,(v[1:]!=v[:-1]) | (f[ix][1:]!=f[ix][:-1])])
    end=np.r_[start[1:],len(v)]
    mids=np.repeat((start+end)/2,end-start)
    out=np.empty(len(v))
    out[ix]=(mids-np.repeat(st,n))/np.repeat(n,n)-.5
    for j in np.linspace(0,len(n)-1,min(12,len(n)),dtype='i4'):
        sl=slice(st[j], st[j]+n[j])
        expected=(rankdata(values[sl],method='average')-.5)/n[j]-.5
        np.testing.assert_array_equal(out[sl],expected)
    return out


def fields(raw,f,*,prior=None,scale=None):
    st,n=components(f)
    quant={k:mid_quantiles(v,f,st,n) for k,v in raw.items()}
    native={k:v - np.repeat(np.add.reduceat(v,st)/n,n) for k,v in raw.items()}
    if scale is None:
        assert prior is not None
        scale=float(np.sqrt(np.mean(native['real'][prior]**2)))
    assert np.isfinite(scale)
    fields={PRIMARY:quant['real']-quant['sham']}
    within_real=quant['real']-quant['real_order_sham4']
    within_sham=quant['sham_real_order']-quant['sham_order_sham4']
    fields.update(within_real=within_real,within_sham=within_sham,
                  difference_in_differences=within_real-within_sham)
    for arm in ARMS:
        fields['rank_'+arm]=quant[arm]
        fields['raw_'+arm]=native[arm]/max(scale,1e-8)
    return fields,scale


def support(f,i):
    source=WORK/'val'
    def load(name):
        return np.load(source/(name+'.npy'),mmap_mode='r')
    st,n=components(f)
    np.testing.assert_array_equal(load('feed'),f)
    np.testing.assert_array_equal(load('item'),i)
    ctx=load('ctx')
    np.testing.assert_array_equal(ctx,np.repeat(ctx[st],n))
    np.testing.assert_array_equal(load('feed_key')[ctx[st]],f[st])
    lens=np.minimum(load('hlen')[ctx[st]],128)
    assert (lens>=0).all()
    return lens


def source_separation():
    def arr(part,name):
        return np.load(WORK/part/(name+'.npy'),mmap_mode='r')
    parts=('early-same','early-diff')
    users=np.unique(np.concatenate([arr(p,'uid') for p in parts]))
    feeds=np.unique(np.concatenate([arr(p,'feed_key') for p in parts]))
    val_user=arr('val','uid')
    overlaps=np.intersect1d(users[users>0],val_user[val_user>0]).size
    shared_feeds=np.intersect1d(feeds,arr('val','feed_key')).size
    end=int(max(arr(p,'time').max() for p in parts))
    start=int(arr('val','time').min())
    assert end<start and shared_feeds==0 and overlaps==0
    return dict(source_last_timestamp=end,validation_first_timestamp=start,shared_feeds=int(shared_feeds),
                shared_known_buyers=int(overlaps),training_datasets={p:digest(WORK/p/'dataset.json') for p in parts},
                validation_dataset_sha256=digest(WORK/'val'/'dataset.json'))


def provenance(split,path):
    recipe=read(HERE/'training_protocol.json')
    assert recipe['source_train']==['early-same','early-diff']
    assert recipe['model_source_sha256']==digest(HERE/'model.py')
    exported=read(HERE/f'export-{split}.json')
    assert exported['sha256']==digest(path) and exported['dataset_sha256']==digest(WORK/split/'dataset.json')
    fit=read(HERE/'fit.json')
    hashes={}
    for arm in ARMS:
        hashes[arm]=digest(WORK/f'trajectory-{arm}.pt')
        assert hashes[arm]==fit['arms'][arm]['sha256']
    return dict(models=hashes, recipe_sha256=digest(HERE/'training_protocol.json'),export_sha256=digest(HERE/f'export-{split}.json'))


def extended(a,b,y,f):
    result=compare(a,b,y)
    ar,br=a['rank'],b['rank']
    st,_=components(f)
    pos=y>0
    gained=pos & (ar<=10) & (br>10)
    lost=pos & (ar>10) & (br<=10)
    gains=np.add.reduceat(gained.astype('i4'),st)
    losses=np.add.reduceat(lost.astype('i4'),st)
    result.update(top10_positives_entered=int(gained.sum()),top10_positives_lost=int(lost.sum()),
                  feeds_net_top10_helped=int((gains>losses).sum()),feeds_net_top10_hurt=int((gains<losses).sum()))
    return result


def diagnostic(a,ref,y,f,h,delta):
    st,n=components(f)
    r,s=ref['rank'],a['rank']
    groups={'length_5_50':(n>=5)&(n<=50),'length_51_119':(n>=51)&(n<=119),'length_120plus':n>=120,
            'history_0_1':h<=1,'history_2_5':(h>=2)&(h<=5),'history_6_20':(h>=6)&(h<=20),'history_21plus':h>=21}
    activity=np.maximum.reduceat(delta,st)>np.minimum.reduceat(delta,st)
    out={}
    d=a['ndcg']-ref['ndcg']
    for name,mask in groups.items():
        if not mask.any():
            out[name]=dict(feeds=0)
            continue
        positive=y>0
        row=np.repeat(mask,n)
        won=(s<=10)&(r>10)&positive&row
        lost=(s>10)&(r<=10)&positive&row
        out[name]=dict(feeds=int(mask.sum()),variable_signal_feeds=int((mask&activity).sum()),
                       positive_items=int((row&positive).sum()),delta=float(d[mask].mean()),
                       top1_helped=int((y[a['top'][mask]]>y[ref['top'][mask]]).sum()),
                       top1_hurt=int((y[a['top'][mask]]<y[ref['top'][mask]]).sum()),
                       top10_entered=int(won.sum()),top10_lost=int(lost.sum()),deep_to_top10=int((won&(r>30)).sum()))
    discount=1/np.log2(np.arange(n.max())+2)
    idcg=np.r_[0.,np.cumsum(discount)][np.add.reduceat(y,st).astype('i4')]
    item_dcg=(discount[s-1]-discount[r-1])*y/np.repeat(np.maximum(idcg,1.),n)
    where={}
    for tag,mask in [('1',r==1),('2-10',(r>=2)&(r<=10)),('11-30',(r>=11)&(r<=30)),('31+',r>30)]:
        pos=mask&(y>0)
        where[tag]=dict(positive_items=int(pos.sum()),up=int((pos&(s<r)).sum()),down=int((pos&(s>r)).sum()),
                        entered_top10=int((pos&(s<=10)&(r>10)).sum()),left_top10=int((pos&(s>10)&(r<=10)).sum()),
                        delta_contribution_all_feeds=float(item_dcg[pos].sum()/len(st)))
    np.testing.assert_allclose(sum(v['delta_contribution_all_feeds'] for v in where.values()),d.mean(),rtol=0,atol=1e-13)
    return dict(feed_segments=out, incumbent_positive_rank=where)


def fit(d,signals):
    f,i,y,b,prior=[d[k] for k in ('f','i','y','b','prior')]
    st,_=components(f)
    assert prior[st].sum()==2524
    judge=official_scorer()
    cal={}
    for name,v in signals.items():
        case,w=fit_weight(b,v,d)
        oracle=assess(case[prior],f[prior],i[prior],y[prior],judge)
        np.testing.assert_allclose(oracle['summary']['ndcg'],max(w['ndcg_grid']),rtol=0,atol=1e-12)
        cal[name]=dict(**w,selected_ndcg=oracle['summary']['ndcg'])
    return cal


def evaluate(path):
    d,meta=inputs()
    f,i,y,b,t=[d[k] for k in ('f','i','y','b','t')]
    keys=pl.DataFrame({'feed_id':f,'item_id':i})
    st,n=components(f)
    h=support(f,i)
    vals=keyed(path,keys)
    signals,scale=fields(vals,f,prior=d['prior'])
    cal=fit(d,signals)
    judge=official_scorer()
    result=dict(score_sha256=digest(path),protocol_sha256=digest(PROTOCOL),evaluator_sha256=digest(HERE/'evaluate.py'),
                grid=GRID,primary=PRIMARY,rows=len(f),feeds=len(st),public_incumbent=.3727161009,
                protected_base_sha256=meta['prior_sha256'],judge_sha256=meta['judge_sha256'],sources=source_separation(),
                inference=provenance('val',path),
                calibration=dict(feeds=2524,baseline_fit_feeds=5006,common_native_rms=scale,arms=cal),waves={})
    params={k:(k,w['weight']) for k,w in cal.items()}
    for kind in ('rank','raw'):
        for ctrl in ('bag','sham'):
            name=kind+'_'+ctrl
            params[name+'_fixed']=(name,cal[kind+'_real']['weight'])
    params['within_sham_fixed']=('within_sham',cal['within_real']['weight'])
    for wave,sel in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy,bb=[a[sel] for a in (f,i,y,b)]
        refs=assess(bb,ff,ii,yy,judge)
        np.testing.assert_allclose(refs['ndcg'].mean(),BASE_NDCG[wave],rtol=0,atol=1e-12)
        assessments={'base':refs}
        for name,(model,w) in params.items():
            assessments[name]=assess(merge(bb,signals[model][sel],w),ff,ii,yy,judge) if w else refs
        comparisons={name+'_minus_base':extended(new,refs,yy,ff) for name,new in assessments.items() if name!='base'}
        for kind in ('rank','raw'):
            name=kind+'_real'
            for ctrl in ('sham','bag','sham_fixed','bag_fixed'):
                other=kind+'_'+ctrl
                comparisons[name+'_minus_'+other]=extended(assessments[name],assessments[other],yy,ff)
        for control in ('within_sham','within_sham_fixed'):
            comparisons['within_real_minus_'+control]=extended(assessments['within_real'],assessments[control],yy,ff)
        details={k:diagnostic(assessments[k],refs,yy,ff,h[sel[st]],signals[k][sel]) for k in ELIGIBLE}
        result['waves'][wave]=dict(feeds=int(sel[st].sum()),rows=int(sel.sum()),positives=int(yy.sum()),
                official_ndcg={k:v['summary']['ndcg'] for k,v in assessments.items()},comparisons=comparisons,
                diagnostics=details)
    result['passes_both']={name:bool(all(w['comparisons'][name+'_minus_base']['delta']>0 for w in result['waves'].values()))
                           for name in ELIGIBLE}
    save(RESULT,result)
    for name in signals:
        print(name,cal[name]['weight'],[w['comparisons'][name+'_minus_base']['delta'] for w in result['waves'].values()])


def release(path,arm):
    report=read(RESULT)
    assert report['passes_both'][arm] and report['score_sha256']==digest(WORK/'values-val.parquet')
    assert report['protocol_sha256']==digest(PROTOCOL)
    replay=provenance('test',path)
    for k in ('models','recipe_sha256'):
        assert report['inference'][k]==replay[k]
    reference=read(PUBLIC_DIR/'public-result.json')
    assert reference['local_sha256']==digest(INCUMBENT)
    base=pl.read_parquet(INCUMBENT).sort(KEYS)
    vals=keyed(path,base.select(KEYS))
    signals,_=fields(vals,base['feed_id'].to_numpy(),scale=report['calibration']['common_native_rms'])
    w=report['calibration']['arms'][arm]['weight']
    scores=merge(base['score'].to_numpy(),signals[arm],w)
    out=HERE/f'submission-trajectory-{arm.replace("_","-")}.parquet'
    template=pl.read_parquet(TEMPLATE)
    with TemporaryDirectory(dir=HERE) as td:
        temp=Path(td)/'submission.parquet'
        write_submission(base.select(KEYS).with_columns(pl.Series('score',scores)),TEMPLATE,temp)
        back=pl.read_parquet(temp)
        assert back.schema==template.schema and back.select(KEYS).equals(template.select(KEYS))
        np.testing.assert_array_equal(back.sort(KEYS)['score'],scores)
        temp.replace(out)
    save(out.with_suffix('.json'),dict(sha256=digest(out),input_sha256=digest(path),val_report_sha256=digest(RESULT),
         public_base_sha256=reference['local_sha256'],base_public=reference['public_ndcg'],
         template_sha256=digest(TEMPLATE),arm=arm,alpha=w,rows=len(base),feeds=base['feed_id'].n_unique(),inference=replay,submitted=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--release',choices=ELIGIBLE)
    args=p.parse_args()
    if args.release:
        release(WORK/'values-test.parquet',args.release)
    else:
        evaluate(WORK/'values-val.parquet')

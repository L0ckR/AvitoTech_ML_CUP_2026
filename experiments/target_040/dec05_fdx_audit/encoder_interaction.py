"""Paired candidate-token interactions with the actual trajectory heads and controls."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds, read_flat
from avito_ranker.features.store import load_input
from avito_ranker.metrics import ndcg_per_feed
from avito_ranker.training.finetune import check_folds, user_folds

from ..dec04_readout.ridge import fisher, fit
from ..dec04_signal.fit import center
from ..dec04_stack.scores import official_report
from ..dec04_terminal.teacher import normalize
from ..fdx_pilot import blend, verify
from ..fdx_pilot.adapt import temporal_split
from . import encoder_probe as enc
from .replay import FULL, HOST, OUT

ROOT = OUT / 'interaction'
SOURCES = ('token_only','proxy','shuffled','original')
ALPHA = (0., .25, .5, 1.)
MIN_DELTA = .00025
FISHER_RIDGE = .5


def publish(name, content):
    p = ROOT / name
    stage = p.with_suffix('.tmp')
    stage.write_text(json.dumps(content,indent=2)+'\n')
    stage.replace(p)


def shuffled_rows(feed_row, category):
    rng=np.random.default_rng(4519)
    order=np.lexsort((rng.random(len(feed_row)),category,feed_row))
    new=np.r_[True,(np.diff(feed_row[order])!=0)|(np.diff(category[order])!=0)]
    starts=np.flatnonzero(new)
    ends=np.r_[starts[1:],len(order)]-1
    donor=np.empty_like(order)
    donor[order[:-1]]=order[1:]
    donor[order[ends]]=order[starts]
    assert np.array_equal(feed_row,feed_row[donor]) and np.array_equal(category,category[donor])
    assert len(np.unique(donor))==len(order)
    return donor


def source(split):
    t,off,n,g,keys=enc.aligned(split)
    anchor=np.load(FULL/f'fdx-{split}.npy')
    heads=enc.design(split,t,g,keys)
    tok=np.load(HOST/f'dec04_readout/fdx-{split}.npy',mmap_mode='r')
    assert tok.shape==(len(g),116)
    aligned=np.corrcoef(normalize(anchor,n), normalize(np.asarray(tok[:,0],dtype='f4'),n))[0,1]
    assert aligned>.975
    # The first twelve of the frozen, label-independent projected final token coordinates.
    # Saturation bounds leverage of token outliers. Count bins are fixed without fitting on either fold.
    context=np.empty((len(g),15),dtype='f4')
    context[:,:12]=np.tanh(tok[:,2:14].astype('f4')/1.5)
    count=load_input(split,'it_hist_all_luo')
    cv=load_input(split,'seq_cv_norm')
    assert np.isfinite(count).all() and np.isfinite(cv).all()
    context[:,12]=count<=0
    context[:,13]=np.tanh(np.log1p(np.maximum(count,0))/4)
    context[:,14]=np.tanh(cv.astype('f4'))
    base=np.column_stack([center(anchor[:,None],n),context])
    donor=shuffled_rows(g,read_flat(split,'cand_category_id'))
    sources={'token_only':None,'proxy':heads['local'],'original':heads['original'],
             'shuffled':heads['original'][donor]}
    audit={'candidate_rows':len(anchor),'projected_token_logit_correlation':float(aligned),
           'rows_permuted_within_feed_and_category':int(np.sum(donor!=np.arange(len(g)))),
           'cold_count_zero_fraction':float(context[:,12].mean())}
    return t,off,n,g,keys,anchor,base,sources,audit


def matrix(common, heads):
    if heads is None:
        return common
    # Shared 16 columns, plus three heads, plus 15 conditioning slopes per head.
    x=np.empty((len(common),64),dtype='f4')
    x[:,:16]=common
    x[:,16:19]=heads
    for k in range(3):
        x[:,19+15*k:34+15*k]=common[:,1:]*heads[:,k:k+1]
    assert np.isfinite(x).all()
    return x


def forward_select():
    t,off,n,g,keys,a,common,sources,audit=source('val')
    lab=verify.validation_frame(SimpleNamespace(flat=blend.FLAT,raw=blend.TEMPLATE.parent),t,g,keys)
    y=lab['target'].to_numpy()
    _,train_ids,waves=temporal_split()
    allowed=np.isin(np.arange(len(n)),train_ids)
    early=waves['early']
    m=n[early]; rr=early[g]
    def early_metric(v): return ndcg_per_feed(v[rr],y[rr],m.cumsum()-m,m)
    users=t['user_id'].to_numpy(); feeds=t['feed_id'].to_numpy()
    choices={}; early_perf={'plain':early_metric(a)}; temporal={}; coeffs={}
    for name in SOURCES:
        x=matrix(common,sources[name]); w=fit(fisher(x,a,y,n,allowed),x.shape[1],FISHER_RIDGE)
        residual=x@w
        curve={alpha:early_metric(a+alpha*residual) for alpha in ALPHA}
        alpha=max(curve,key=lambda z:curve[z].mean())
        early_perf[name]=curve[alpha]
        temporal[name]=a+alpha*residual
        coeffs[name]=alpha*w
        choices[name]=dict(alpha=alpha,early_grid={z:float(p.mean()) for z,p in curve.items()})
        del x
    best_control=max(('plain','token_only','proxy','shuffled'),key=lambda k:early_perf[k].mean())
    early_pair=blend.pair(early_perf['original'],early_perf[best_control],users[early],feeds[early])
    passed=bool(choices['original']['alpha']>0 and early_pair['delta_ndcg']>=MIN_DELTA)
    hist=HOST/'dec04_ensemble/historical-independent'
    hist_time=normalize(np.load(hist/'temporal-val.npy'),n)
    tc=normalize(temporal['original'],n)-normalize(a,n)
    hist_grid={w:float(early_metric(hist_time+w*tc).mean()) for w in ALPHA}
    hist_w=max(hist_grid,key=hist_grid.get)
    sel=dict(choices=choices,control=best_control,control_early=float(early_perf[best_control].mean()),
             plain_early=float(early_perf['plain'].mean()),original_vs_control=early_pair,
             threshold=MIN_DELTA,passed=passed,hist_grid=hist_grid,hist_weight=hist_w,
             fit_feeds=int(allowed.sum()),selection_feeds=int(early.sum()),ridge=FISHER_RIDGE,
             original_corpus='all_id64 step 1255/7866; earliest eval snapshot per known buyer',val_inputs=audit)
    publish('early-selection.json',sel)
    print('early decision', sel,flush=True)
    folds=user_folds(users,5); check_folds(users,folds)
    test_users=read_feeds('test')['user_id'].to_numpy()
    common_train=~np.isin(users,test_users[test_users>0])
    late=waves['late']; masks={'all':np.ones_like(early),'early':early,'late':late}
    oofs={}; oof_weights={}; paired={}; waves_out={}; per={'plain':ndcg_per_feed(a,y,off,n)}
    for name in SOURCES:
        alpha=choices[name]['alpha']
        x=matrix(common,sources[name]); oo=a.copy(); ws=[]
        if alpha:
            # The Fisher gradient and Hessian add across buyer folds. Held-out labels never enter their own fit.
            mask=[np.isin(np.arange(len(n)),hold) for _,hold in folds]
            parts=[fisher(x,a,y,n,common_train & v) for v in mask]
            sumh,sumg,num=tuple(sum(v[i] for v in parts) for i in range(3))
            for j,m in enumerate(mask):
                h,b,c=parts[j]; w=alpha*fit((sumh-h,sumg-b,num-c),x.shape[1],FISHER_RIDGE)
                oo[m[g]]=a[m[g]]+x[m[g]]@w; ws.append(w)
        else:
            ws=[np.zeros(x.shape[1],'f4')]
        oof_weights[name]=np.mean(ws,axis=0); oofs[name]=oo
        per[name]=ndcg_per_feed(oo,y,off,n)
        waves_out[name]={'oof':official_report(lab,oo,t,g,masks)[0],
                         'forward':official_report(lab,temporal[name],t,g,waves)[0]}
        del x
    for name in ('plain','token_only','proxy','shuffled'):
        control_time=a if name=='plain' else temporal[name]
        paired[name]={'oof':blend.pair(per['original'],per[name],users,feeds),
                      'late':blend.pair(ndcg_per_feed(temporal['original'],y,off,n)[late],
                                        ndcg_per_feed(control_time,y,off,n)[late],users[late],feeds[late])}
    ho=normalize(np.load(hist/'oof-val.npy'),n)
    ht=hist_time+hist_w*tc
    hm=ho+hist_w*(normalize(oofs['original'],n)-normalize(a,n))
    hr={}
    for label,mask,b,v in (('oof',masks['all'],ho,hm),('late',late,hist_time,ht)):
        bv=ndcg_per_feed(b,y,off,n)[mask]; rs=ndcg_per_feed(v,y,off,n)[mask]
        hr[label]=dict(anchor=float(bv.mean()),ndcg=float(rs.mean()),paired=blend.pair(rs,bv,users[mask],feeds[mask]))
    result=dict(selection=sel,results=waves_out,plain={wave:float(per['plain'][m].mean()) for wave,m in masks.items()},
                paired_original_vs=paired,historical_transfer=hr,source_token_sha256=blend.sha256(HOST/'dec04_readout/fdx-val.npy'),
                official=official_report(lab,a,t,g,{'all':masks['all']})[1])
    if passed:
        np.save(ROOT/'original-oof-val.npy',oofs['original']); np.save(ROOT/'original-temporal-val.npy',temporal['original'])
        np.save(ROOT/'coefficients.npy',oof_weights['original']); np.save(ROOT/'historical-oof-val.npy',hm)
        np.save(ROOT/'historical-temporal-val.npy',ht)
    publish('results.json',result)
    Path(__file__).with_name('interaction-results.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    ROOT.mkdir(exist_ok=True,parents=True)
    if not (ROOT/'results.json').is_file():
        res=forward_select()
    else:
        res=json.loads((ROOT/'results.json').read_text())
    if not res['selection']['passed'] or 'file' in res:
        return
    if not (enc.ROOT/'test.npy').is_file():
        model,items=enc.restore();enc.encode(model,items,'test');del model,items
    t,_,n,_,keys,a,common,sources,audit=source('test')
    score=a+matrix(common,sources['original'])@np.load(ROOT/'coefficients.npy')
    np.save(ROOT/'original-test.npy',score); res['test_inputs']=audit
    res['file']=blend.serialize_submission(ROOT/'submission.parquet',score,keys,blend.TEMPLATE)
    w=res['selection']['hist_weight']
    if w:
        ha=normalize(np.load(HOST/'dec04_ensemble/historical-independent/test.npy'),n)
        hist=ha+w*(normalize(score,n)-normalize(a,n))
        np.save(ROOT/'historical-test.npy',hist)
        res['historical_file']=blend.serialize_submission(ROOT/'submission-historical.parquet',hist,keys,blend.TEMPLATE)
    publish('results.json',res)
    Path(__file__).with_name('interaction-results.json').write_text(json.dumps(res,indent=2)+'\n')


if __name__=='__main__':
    main()

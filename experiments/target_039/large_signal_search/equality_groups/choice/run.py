"""Learn candidate-specific choices across and within recovered catalogue groups from logged buyers."""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.optimize import minimize

from .fields import HERE,WORK,SLATE,VISUAL,MATCH,output
from ...choice_expert import data as source
from ...personal_matrix.evaluate import BASE,prepare
from ....learner.fit import FIT_END,TUNE_END
from experiments.neural_fulltrain_20261117.compare import ordinal,per_feed_ndcg
from experiments.target_039.position_permutation.refit.evaluate import official_scorer

CUTOFF=1789603200  # September 17 UTC
ROUNDS=140
ARMS=['neutral','real','donor']
COMMON=['cat','entity','f1','f2','f3','f4','f5',*SLATE,*VISUAL]


def make_x(fields,arm,ids=None):
    get=lambda k: fields[k] if ids is None else fields[k][ids]
    return np.column_stack((get('cat'),get('entity'),get('common'),*([get(arm)] if arm!='neutral' else []))).astype(np.float32)


def position_margin(slot,end,n,fit,y):
    dist=end-slot
    band=np.digitize(n,[8,16,32,64,128,220])
    pos=np.digitize(slot,[1,2,4,8,16,30,60,90,120,180])
    tail=np.digitize(dist,[1,2,3,5,10,20,40,80])
    code=(band*12+pos)*10+tail
    ncell=np.bincount(code[fit],minlength=1000)
    npos=np.bincount(code[fit],weights=y[fit],minlength=1000)
    p=(npos+100*y[fit].mean())/(ncell+100)
    return (np.log(p)-np.log1p(-p))[code]


def group_sizes(feed):
    return np.diff(np.r_[0,1+np.flatnonzero(np.diff(feed)),len(feed)])


def prod_pair(feed,y,margin,group):
    sizes=group_sizes(feed); start=np.r_[0,np.cumsum(sizes)[:-1]]
    # The saved raw choices put the positive first; no ordinal tie is awarded for this storage convention.
    assert y[start].all() and int(y.sum())==len(start)
    pos=np.repeat(start,sizes); diff=margin[pos]-margin
    valid=y==0
    within=(group[pos]==group)&(group>0)
    return {k:{'pairs':int(m.sum()),'fraction_correct':float(((diff[m]>0)+.5*(diff[m]==0)).mean())}
            for k,m in [('all',valid),('same_known_group',valid&within),('different_known_groups',valid&~within&(group[pos]>0)&(group>0))] if m.any()}


def fit(table):
    dest=output(table)
    with np.load(dest/'train.npz') as p: tr=dict(p)
    with np.load(source.WORK/'train.npz') as z:
        f,t,uid,slot,mask,end,y=(z[k] for k in ['feed','timestamp','uid','slot','mask','maxpos','target'])
    feed=tr['feed_idx']; y=y[mask]
    fit=t[feed]<CUTOFF
    seen=np.unique(uid[t<CUTOFF])
    check=(t[feed]>=CUTOFF)&(uid[feed]>0)&~np.isin(uid[feed],seen)
    # Shuffle rows inside each query before boosting so even gradient ties are independent of storage order.
    ix=np.flatnonzero(fit)
    ix=ix[np.lexsort((np.random.default_rng(831681).random(len(ix)),feed[ix]))]
    initial=position_margin(slot[mask].astype(int),end[feed].astype(int),tr['common'][:,5],fit,y)
    n=group_sizes(feed[ix])
    assert len(n)==len(np.unique(feed[fit]))
    cfg={'objective':'lambdarank','lambdarank_truncation_level':9,'learning_rate':.045,'num_leaves':31,'min_data_in_leaf':512,
         'max_bin':63,'lambda_l2':8.,'cat_l2':12,'cat_smooth':30,'min_data_per_group':200,
         'seed':666,'num_threads':6,'force_col_wise':True,'deterministic':True,'verbosity':-1}
    report={'fit_feeds':len(n),'fit_rows':len(ix),'production_check_feeds':len(np.unique(feed[check])),
            'production_check_rows':int(check.sum()),'cut_utc_epoch':CUTOFF,'rounds':ROUNDS,'params':cfg,'check':{}}
    for arm in ARMS:
        path=dest/f'model_{arm}.txt'
        if path.exists(): model=lgb.Booster(model_file=str(path))
        else:
            x=make_x(tr,arm,ix)
            names=COMMON+(MATCH if arm!='neutral' else [])
            model=lgb.train(cfg,lgb.Dataset(x,label=y[ix],group=n,init_score=initial[ix],feature_name=names,
                            categorical_feature=['cat','entity']),num_boost_round=ROUNDS)
            del x
            model.save_model(str(path))
        val=model.predict(make_x(tr,arm,np.flatnonzero(check)),num_threads=6,raw_score=True)
        report['check'][arm]={'personal_plus_catalogue':prod_pair(feed[check],y[check],val,tr['entity'][check]),
                              'with_exposure_offset':prod_pair(feed[check],y[check],val+initial[check],tr['entity'][check])}
        print('Trained',arm,report['check'][arm]['personal_plus_catalogue'],flush=True)
    (dest/'training.json').write_text(json.dumps(report,indent=2)+'\n')
    del tr
    return report


def calibration(base,neutral,extra):
    f=base['feed']; y=base['y']; fit=base['fit']
    size=base['size']; q=(base['ranks'].astype(float)-.5)/size
    initial=np.log(q)-np.log1p(-q)
    xs=np.column_stack((neutral,*([extra-neutral] if extra is not None else [])))
    mean=xs[fit].mean(0); sd=xs[fit].std(0).clip(.05)
    xx=np.column_stack((initial,(xs-mean)/sd))
    x=xx[fit]; yf=y[fit].astype(float); ff=f[fit]
    st=np.r_[0,np.flatnonzero(np.diff(ff))+1]; n=group_sizes(ff)
    yf/=np.repeat(np.add.reduceat(yf,st),n)
    def opt(w):
        p=x@w
        ex=np.exp(p-np.repeat(np.maximum.reduceat(p,st),n))
        pr=ex/np.repeat(np.add.reduceat(ex,st),n)
        return -yf@np.log(pr.clip(1e-100))/len(st)+.001*(w[1:]@w[1:]), x.T@(pr-yf)/len(st)+np.r_[0,.002*w[1:]]
    res=minimize(opt,np.r_[.45,np.zeros(xs.shape[1])],jac=True,method='L-BFGS-B',bounds=[(.05,4)]+[(-2,2)]*xs.shape[1])
    assert res.success
    return xx@res.x,res.x.tolist()


def within_ranks(f,group,neutral,arm):
    new=neutral.copy()
    z=np.flatnonzero(group>0)
    destinations=np.lexsort((neutral[z],group[z],f[z]))
    replacement=np.lexsort((arm[z],group[z],f[z]))
    new[z[replacement]]=neutral[z[destinations]]
    return new


def real_pairs(f,y,group,score):
    counts=np.zeros(3,np.int64); totals=np.zeros(3)
    st=np.r_[0,np.flatnonzero(np.diff(f))+1,len(f)]
    for a,b in zip(st,st[1:]):
        positive=y[a:b].astype(bool)
        dif=score[a:b][positive,None]-score[a:b][~positive]
        g1=group[a:b][positive,None];g2=group[a:b][~positive]
        known=(g1>0)&(g2>0)
        correct=(dif>0)+.5*(dif==0)
        for j,ok in enumerate([np.ones_like(known),known&(g1==g2),known&(g1!=g2)]):
            counts[j]+=ok.sum();totals[j]+=correct[ok].sum()
    return {k:{'pairs':int(n),'probability':float(v/n) if n else None} for k,n,v in zip(['all','same_known_group','different_known_groups'],counts,totals)}


def evaluate(table,training):
    dest=output(table)
    with np.load(dest/'val.npz') as p: val=dict(p)
    if not BASE.exists(): prepare()
    with np.load(BASE) as p: base=dict(p)
    with np.load(source.WORK/'val.npz') as p:
        np.testing.assert_array_equal(base['feed'],p['feed'][val['feed_idx']])
        for k,v in [('item','item'),('y','target')]: np.testing.assert_array_equal(base[k],p[v])
    f,i,y,t=(base[k] for k in ['feed','item','y','t'])
    group=val['entity']; raw={}
    for arm in ARMS:
        model=lgb.Booster(model_file=str(dest/f'model_{arm}.txt'))
        raw[arm]=model.predict(make_x(val,arm),raw_score=True,num_threads=6)
    scores={'current':base['ranks']}; coeff={}
    for k in ARMS:
        scores['direct_'+k]=ordinal(f,i,raw[k])
        score,coeff[k]=calibration(base,raw['neutral'],None if k=='neutral' else raw[k])
        scores['stack_'+k]=ordinal(f,i,score)
        if k!='neutral': scores['within_'+k]=within_ranks(f,group,scores['stack_neutral'],scores['stack_'+k])
    scorer=official_scorer()
    out={'table':str(table),'table_cache':dest.name,'training':training,'oof_fit_feeds':int(len(np.unique(f[base['fit']]))),
         'calibration':coeff}
    for wave,mask in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        values={}
        detail={}
        slim=pl.DataFrame({'feed_id':f[mask],'target':y[mask]})
        for k,v in scores.items():
            _,values[k]=per_feed_ndcg(f[mask],y[mask],v[mask])
            official=scorer(slim.with_columns(pl.Series('score',v[mask],dtype=pl.Float32)))
            np.testing.assert_allclose(official['ndcg'],values[k].mean(),atol=1e-12,rtol=0)
            detail[k]={'ndcg':float(values[k].mean()),'top1_changed':int(((v[mask]==base['size'][mask])&(scores['current'][mask]!=base['size'][mask])).sum())}
        comparisons=[('stack_real','current'),('stack_real','stack_neutral'),('stack_real','stack_donor'),
                     ('direct_real','direct_neutral'),('direct_real','direct_donor'),
                     ('within_real','stack_neutral'),('within_real','within_donor')]
        ff=f[mask]; length=group_sizes(ff)
        result={'feeds':len(length),'score':detail,'pair_discrimination':{},'comparisons':{}}
        for k in ['neutral','real','donor']: result['pair_discrimination'][k]=real_pairs(ff,y[mask],group[mask],raw[k][mask])
        for k,g in [('all',np.ones(len(length),bool)),('120plus',length>=120),('shorter',length<120)]:
            result['comparisons'][k]={}
            for arm,ref in comparisons:
                delta=(values[arm]-values[ref])[g]
                result['comparisons'][k][arm+'_minus_'+ref]={'delta':float(delta.mean()),'higher':int((delta>1e-12).sum()),'lower':int((delta< -1e-12).sum()),'feeds':len(delta)}
        out[wave]=result
        print(wave,result['comparisons']['all'],flush=True)
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--table',type=Path,required=True);args=ap.parse_args()
    evaluate(args.table,fit(args.table))

"""Learn target-policy outcomes from complete production slates under four position regimes."""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from ..assignment_competition.stage import WORK as ASSIGNMENT
from ..witness_choice.stage import WORK as SOURCE
from ..witness_choice.learn import STATIC
from ..choice_expert.evaluate import components, ranked_metrics

HERE = Path(__file__).resolve().parent
WORK = Path('/tmp/avito-position-standardization')
ARMS = ('ordinary','outcome','ips','augmented','shuffled')


def data(split):
    d = pl.read_parquet(SOURCE/split/'rows.parquet')
    f = d['feed_id'].to_numpy()
    starts, n = components(f)
    h = np.load(ASSIGNMENT/(split+'.npy'),mmap_mode='r')
    x = np.column_stack((d.select(STATIC).to_numpy(),np.repeat(np.log1p(n),n),h[:,:4])).astype('f4')
    return d,x,starts,n


def regime(d, starts, n):
    p = d['pos'].to_numpy()
    last = np.maximum.reduceat(p, starts)
    upper = np.repeat(last,n)
    terminal = (p == np.where(upper>=30, upper, upper-2))
    a = np.where(terminal, 3, np.where(p<10,0,np.where(p<40,1,2))).astype('i4')
    q = np.column_stack([np.add.reduceat((a==j).astype('i4'), starts)/n for j in range(4)]).astype('f4')
    np.testing.assert_allclose(q.sum(1),1,atol=1e-6)
    return a,q,last


def fit(x, y, objective, rounds, w=None, categories=(0,)):
    params=dict(objective=objective,num_leaves=31,learning_rate=.085,min_data_in_leaf=180,
                lambda_l2=10,verbosity=-1,force_col_wise=True,max_bin=81,seed=82603,num_threads=4)
    if objective=='multiclass':
        params['num_class']=4
    return lgb.train(params,lgb.Dataset(x,label=y,weight=w,categorical_feature=list(categories)),
                     num_boost_round=rounds)


def as_regime(x, a):
    return np.column_stack((x, np.broadcast_to(a,len(x)).astype('f4')))


def infer(prop, outcome, x, q, group_start, group_size, actual):
    qm = np.repeat(q,group_size,axis=0)
    prob = prop.predict(x,num_threads=4).astype('f4')
    prob = np.maximum(prob,1e-7)*(qm>0)
    prob /= prob.sum(axis=1,keepdims=True)
    # Match the known counts of occupied slots per menu without seeing candidate outcomes.
    for _ in range(8):
        mean = np.add.reduceat(prob,group_start,axis=0)/group_size[:,None]
        scale = q/np.maximum(mean,1e-12)
        prob *= np.repeat(scale.astype('f4'),group_size,axis=0)
        prob /= prob.sum(axis=1,keepdims=True)
    check = np.add.reduceat(prob,group_start,axis=0)/group_size[:,None]
    local_error=float(np.max(abs(check-q)))
    predictions = np.empty_like(prob)
    for j in range(4):
        for k in range(0,len(x),200000):
            sub=slice(k,k+200000)
            predictions[sub,j] = outcome.predict(as_regime(x[sub],j),num_threads=4)
    row=np.arange(len(x))
    p=prob[row,actual]
    q_observed=qm[row,actual]
    weight=q_observed/p
    detail=dict(margin_max_error=local_error, propensity_logloss=float(-np.mean(np.log(p.clip(1e-12)))),
                menu_only_logloss=float(-np.mean(np.log(q_observed))), weight_before_clipping_mean=float(weight.mean()),
                weight_clipped_fraction=float((weight>8).mean()), weight_quantiles=np.quantile(weight,[.5,.9,.99,.999,1]).tolist(),
                effective_fraction=float(np.mean(weight.clip(max=8))**2/np.mean(weight.clip(max=8)**2)))
    return (qm*predictions).sum(1), predictions[row,actual], np.minimum(weight,8), detail


def permute_residual(residual,group,a):
    rng=np.random.default_rng(17821)
    sort=np.lexsort((rng.random(len(a)),a,group))
    breaks=(group[sort[1:]]!=group[sort[:-1]])|(a[sort[1:]]!=a[sort[:-1]])
    st=np.r_[0,np.flatnonzero(breaks)+1]; n=np.diff(np.r_[st,len(a)])
    perm=np.roll(sort,-1)
    perm[st+n-1]=sort[st]
    out=np.empty_like(sort);out[sort]=perm
    assert np.array_equal(a[out],a) and np.array_equal(group[out],group)
    return residual[out],float((out!=np.arange(len(a))).mean())


def main():
    WORK.mkdir(exist_ok=True)
    d,x,st,n=data('production')
    y,t,f,i=[d[k].to_numpy() for k in ('target','timestamp','feed_id','item_id')]
    a,q,last=regime(d,st,n)
    tfeed=t[st]
    bound=np.sort(tfeed)[[len(n)//3,len(n)*5//6]]
    early,mid,late=tfeed<bound[0],(tfeed>=bound[0])&(tfeed<bound[1]),tfeed>=bound[1]
    assert sum(map(np.sum,(early,mid,late)))==90000
    en, target, held = (np.repeat(j,n) for j in (early,mid,late))
    nuisance=np.column_stack((x,np.repeat(np.column_stack((np.log1p(last),q)).astype('f4'),n,axis=0)))
    prop=fit(nuisance[en],a[en],'multiclass',55)
    obs=fit(as_regime(nuisance[en],a[en]),y[en],'binary',95,categories=(0,nuisance.shape[1]))
    print('Fitted position and observation models',flush=True)
    after=~en
    s1,n1=components(f[after])
    dm,m,w,audit=infer(prop,obs,nuisance[after],q[~early],s1,n1,a[after])
    del nuisance
    aa=a[after]; yy=y[after].astype('f4'); resid=w*(yy-m)
    shuffled,rate=permute_residual(resid,f[after],aa)
    labels=dict(ordinary=yy,outcome=dm,ips=w*yy,augmented=dm+resid,shuffled=dm+shuffled)
    audit.update(permuted_fraction=rate,cutoffs=bound.tolist(),nuisance_feeds=int(early.sum()),
                 student_feeds=int(mid.sum()),source_audit_feeds=int(late.sum()),
                 source_audit_rows=int(held.sum()),propensity_train_rows=int(en.sum()),student_rows=int(target.sum()))
    audit['logged_outcome_calibration_held']={}
    hm=held[after]
    for j in range(4):
        mask=hm&(aa==j)
        audit['logged_outcome_calibration_held'][str(j)]=dict(rows=int(mask.sum()),
                        actual=float(yy[mask].mean()),predicted=float(m[mask].mean()))
    print('AIPW pseudo outcomes constructed',audit['weight_quantiles'],flush=True)
    val,v,_,_=data('val')
    srcx=x[target]; heldx=x[held]
    s2,n2=components(f[target])
    sample_weight=np.repeat(1./n2,n2).astype('f4')
    sample_weight/=sample_weight.mean()
    scores={}
    audit['source_held_logged_ndcg']={}
    for name in ARMS:
        response=labels[name][target[after]]
        response=response-np.repeat(np.add.reduceat(response,s2)/n2,n2)
        student=fit(srcx,response,'regression',120,w=sample_weight)
        student.save_model(str(WORK/(name+'.txt')))
        score=student.predict(heldx,num_threads=4)
        audit['source_held_logged_ndcg'][name]=float(ranked_metrics(score,f[held],i[held],y[held])[0].mean())
        scores[name]=student.predict(v,num_threads=4).astype('f4')
        print(name,audit['source_held_logged_ndcg'][name],flush=True)
    val.select('feed_id','item_id','target').write_parquet(WORK/'keys.parquet')
    np.savez(WORK/'scores.npz',**scores)
    (HERE/'source.json').write_text(json.dumps(audit,indent=2)+'\n')


if __name__=='__main__':
    main()

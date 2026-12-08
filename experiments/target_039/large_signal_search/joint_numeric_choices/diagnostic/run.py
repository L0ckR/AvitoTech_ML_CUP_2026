"""Exact matched marginal null and reveal-one numeric agreement of positive offers."""
import argparse
import hashlib
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize,minimize_scalar
from scipy.special import logsumexp
from ...sequential_transducer.context_readout.fit import make_baseline
from ...target_guided_updates.evaluate import RAW,components,FIT_END,TUNE_END,sup,official_scorer
from ...choice_expert.evaluate import ranked_metrics

HERE=Path(__file__).resolve().parent
SCALES=(0.,.25,.5,1.,2.)
REPS=999
L2=.005
SEED=904321


def save(name,val):
    dest=HERE/name;tmp=dest.with_suffix('.partial.json');tmp.write_text(json.dumps(val,indent=2,allow_nan=False)+'\n');tmp.replace(dest)


def data():
    d,b,cross_fit,_=make_baseline();f,i,t,y,cal=(d[k] for k in ('f','i','t','y','prior'));a,n=components(f);u=sup('val','uid')
    features=['f'+str(j) for j in range(1,6)]
    frame=(pl.scan_parquet(str(RAW/'*.parquet')).select('feed_id','item_id','category_id',*features)
           .explode('item_id','category_id',*features).sort('feed_id','item_id')
           .with_columns([(2*(pl.col(k).rank('average').over('feed_id')-.5)/pl.len().over('feed_id')-1).alias(k) for k in features]).collect())
    np.testing.assert_array_equal(frame['feed_id'],f);np.testing.assert_array_equal(frame['item_id'],i)
    z=frame.select(features).to_numpy().astype('f8');cat=frame['category_id'].to_numpy();gtime=t[a];prior=cal[a]
    later=gtime>FIT_END
    fit=(gtime<gtime[prior].min())&~np.isin(u,u[(later|prior)&(u>0)])
    masks={'fit':fit,'cal':prior,'early':(gtime>FIT_END)&(gtime<=TUNE_END),'late':gtime>TUNE_END}
    assert [int(p.sum()) for p in masks.values()]==[5006,2524,2069,4811] and np.isfinite(z).all()
    np.testing.assert_array_equal(np.repeat(fit,n),cross_fit)
    ordinary=d['b'];np.testing.assert_array_equal(b[~cross_fit],ordinary[~cross_fit])
    different=b!=ordinary
    per_split={}
    for name,g in masks.items():
        m=np.repeat(g,n);v=(b[m].astype('f8')-ordinary[m].astype('f8'))
        per_split[name]=dict(feeds=int(g.sum()),rows=int(m.sum()),different_scores=int((v!=0).sum()),
            feeds_with_different_scores=int(np.maximum.reduceat(different,a)[g].sum()),
            max_absolute_score_change=float(np.max(np.abs(v))),mean_absolute_score_change=float(np.abs(v).mean()))
    changed_order=0;feeds=[]
    for row,(v,l) in enumerate(zip(a,n)):
        s=slice(v,v+l);order=np.lexsort((i[s],-b[s]));rank=np.empty(l,'i4');rank[order]=np.arange(l)
        if fit[row]:changed_order+=int(np.any(order!=np.lexsort((i[s],-ordinary[s]))))
        feeds.append((z[s],cat[s],b[s].astype('f8'),y[s].astype('i1'),i[s],rank))
    receipt=dict(source='sequential_transducer.context_readout.fit.make_baseline',masks_equal=True,
        baseline_sha256=hashlib.sha256(np.ascontiguousarray(b)).hexdigest(),ordinary_sha256=hashlib.sha256(np.ascontiguousarray(ordinary)).hexdigest(),
        fit_feeds_with_changed_candidate_order=changed_order,splits=per_split)
    save('baseline.json',receipt)
    return feeds,masks,u,gtime


@lru_cache(maxsize=None)
def subsets(n,k):
    idx=np.asarray(list(combinations(range(n),k)),'i2');rows=np.zeros((len(idx),n),'f8')
    if k:rows[np.arange(len(idx))[:,None],idx]=1
    return rows


def blocks(feed,strict):
    z,cat,b,y,_,rank=feed;group=(rank//8)*128+(cat if strict else 0)
    ix=np.argsort(group,kind='stable');ret=[]
    for g in np.split(ix,np.where(np.diff(group[ix]))[0]+1):
        k=int(y[g].sum())
        if k:ret.append((g,k))
    return ret


def null_fit(feeds,mask,strict):
    terms=[];truth=[]
    for idx in np.flatnonzero(mask):
        f=feeds[idx];b,y=f[2:4]
        if y.sum()<2:continue
        for g,k in blocks(f,strict):
            if k==len(g):continue
            terms.append(subsets(len(g),k)@b[g]);truth.append(b[g]@y[g])
    # Ragged subgroups grouped by number of possible subsets for a vectorized objective.
    sizes=np.array([len(v) for v in terms]);truth=np.array(truth)
    chunks=[(np.stack([v for i,v in enumerate(terms) if sizes[i]==l]),truth[sizes==l]) for l in np.unique(sizes)]
    def obj(beta):
        return sum((logsumexp(beta*comb,axis=1)-beta*obs).sum() for comb,obs in chunks)
    result=minimize_scalar(obj,bounds=(0.,10.),method='bounded',options={'xatol':1e-8})
    return float(result.x)


def null_measure(feeds,mask,strict,beta,seed):
    rng=np.random.default_rng(seed);actual=[];expected=[];random=np.zeros((REPS,5));partitions=0;movable=0;tot=0
    for fi in np.flatnonzero(mask):
        f=feeds[fi];z,cat,b,y,_,_=f;k0=int(y.sum())
        if k0<2:continue
        tot+=k0
        actual.append(((y@z)**2-y@(z*z))/(k0*(k0-1)))
        means=np.zeros(5);variance=np.zeros(5);sqexp=np.zeros(5);rs=np.zeros((REPS,5));rsq=np.zeros_like(rs)
        for g,k in blocks(f,strict):
            A=subsets(len(g),k);logit=beta*(A@b[g]);pw=np.exp(logit-logsumexp(logit));sumz=A@z[g];sq=A@(z[g]*z[g]);mu=pw@sumz
            means+=mu;variance+=pw@(sumz*sumz)-mu*mu;sqexp+=pw@sq
            pos=rng.choice(len(A),size=REPS,p=pw) if len(A)>1 else np.zeros(REPS,'i2')
            rs+=sumz[pos];rsq+=sq[pos];partitions+=len(A)>1;movable+=k*(len(A)>1)
        expected.append((means*means+variance-sqexp)/(k0*(k0-1)))
        random+=(rs*rs-rsq)/(k0*(k0-1))
    m=np.asarray(actual).mean(0);mu=np.asarray(expected).mean(0);random/=len(actual)
    ref=random.mean(1);x=m.mean()
    return dict(feeds=len(actual),positives=tot,movable_selected=movable,stochastic_blocks=partitions,observed_by_field=m.tolist(),
       expected_by_field=mu.tolist(),excess_by_field=(m-mu).tolist(),observed=float(x),expected=float(mu.mean()),excess=float(x-mu.mean()),
       randomization_replicates=REPS,conditional_one_sided_p=(1+int((ref>=x).sum()))/(REPS+1),
       randomized_mean_025_975=np.quantile(ref,[.025,.975]).tolist(),randomized_null_sd=float(ref.std(ddof=1)),
       conditional_p_by_field=((1+(random>=m).sum(0))/(REPS+1)).tolist())


def category_decomposition(feeds,mask,beta):
    measured=[];expected=[];cells=0;varying=0;nontrivial=0
    for index in np.flatnonzero(mask):
        feed=feeds[index];z,c,b,y,_,_=feed;allcat,cid=np.unique(c,return_inverse=True)
        for cc in range(len(allcat)):
            use=cid==cc
            if use.sum()>1:
                nontrivial+=1;varying+=int(np.ptp(z[use,2])>1e-12)
            cells+=1
        k=int(y.sum())
        if k<2:continue
        observed=np.bincount(cid,weights=y,minlength=len(allcat))
        measured.append((observed@(observed-1))/(k*(k-1)))
        sum_mu=np.zeros(len(allcat));var=sum_mu.copy()
        onehot=np.eye(len(allcat))[cid]
        for g,t in blocks(feed,False):
            choices=subsets(len(g),t);sc=beta*(choices@b[g]);pw=np.exp(sc-logsumexp(sc))
            selected=choices@onehot[g];mu=pw@selected;sum_mu+=mu;var+=pw@(selected*selected)-mu*mu
        expected.append((sum_mu@(sum_mu-1)+var.sum())/(k*(k-1)))
    return dict(observed_same_category_positive_pair_rate=float(np.mean(measured)),expected_same_category_given_base_rank8=float(np.mean(expected)),
                same_category_rate_difference=float(np.mean(measured)-np.mean(expected)),feed_category_cells=cells,
                cells_with_two_or_more_candidates=nontrivial,cells_with_multiple_f3_values=varying)


def conditional_rows(feeds,mask):
    X=[];y=[];sizes=[];feed_owner=[];iid=[];baseline=[]
    for g in np.flatnonzero(mask):
        z,cat,b,label,items,_=feeds[g];anchors=np.flatnonzero(label)
        if len(anchors)<2:continue
        for r in anchors:
            keep=np.arange(len(label))!=r
            X.append(np.column_stack((b[keep],z[keep],cat[keep]==cat[r],z[keep]*z[r])))
            y.append(label[keep]);iid.append(items[keep]);baseline.append(b[keep]);sizes.append(int(keep.sum()));feed_owner.append(g)
    X=np.concatenate(X);y=np.concatenate(y);sizes=np.asarray(sizes);a=np.r_[0,sizes.cumsum()[:-1]]
    _,g,gcount=np.unique(feed_owner,return_inverse=True,return_counts=True);mass=1/gcount[g]/len(gcount)
    prob=y/np.repeat(np.add.reduceat(y,a),sizes)
    return X,y,np.concatenate(iid),np.concatenate(baseline),sizes,a,g,mass,prob


def fit_cond(d,cols):
    Z,_,_,_,n,a,g,w,label=d; x=Z[:,cols].copy()
    p0=np.zeros(x.shape[1]);p0[0]=1
    def obj(p):
        s=x@p;mx=np.maximum.reduceat(s,a);e=np.exp(s-np.repeat(mx,n));sums=np.add.reduceat(e,a);probs=e/np.repeat(sums,n)
        loss=w@(mx+np.log(sums)-np.add.reduceat(label*s,a))
        der=x.T@(np.repeat(w,n)*(probs-label))
        return loss+.5*L2*sum((p-p0)**2),der+L2*(p-p0)
    fit=minimize(obj,p0,jac=True,method='L-BFGS-B',bounds=[(.05,8)]+[(None,None)]*(len(p0)-1),options={'ftol':1e-12,'gtol':1e-8})
    assert fit.success;return fit.x


def rank(scores,d):
    _,y,i,_,n,a,g,w,_=d;s=scores.astype('f4');q=np.repeat(np.arange(len(n)),n)
    nd,top=ranked_metrics(s,q,i,y)
    return dict(ndcg=float(w@nd),top1=float(w@y[top]),case_ndcg=nd)


def reveal(d,basew,fullw,alpha=None):
    Z,y,i,b,n,a,g,w,truth=d
    main=Z[:,:7]@basew;full=Z@fullw
    # Keep the fitted main effects fixed in the diagnostic interaction contrast.
    # Comparing full and main as separate fits is reported separately.
    added=Z[:,7:]@fullw[7:]
    raws={'incumbent':b,'same_model_without_revealed_category':main-Z[:,6]*basew[6],'main_category':main,'full_refit':full}
    cal=[]
    for scale in SCALES:
        cal.append(rank(main+scale*added,d)['ndcg'])
    if alpha is None:alpha=SCALES[int(np.argmax(cal))]
    raws['numeric_given_anchor']=main+alpha*added
    response={'feeds':int(g.max()+1),'reveals':len(g),'scale':alpha,'calibration_grid':cal}
    cum={}
    for k,s in raws.items():
        ranked=rank(s,d);nd=ranked.pop('case_ndcg');cum[k]=nd;response[k]=ranked
        response[k]['ndcg_delta_incumbent']=float(w@(nd-cum['incumbent']))
    response['fixed_model_revealed_category_increment']=float(w@(cum['main_category']-cum['same_model_without_revealed_category']))
    response['increment_vs_main_ndcg']=float(w@(cum['numeric_given_anchor']-cum['main_category']))
    response['increment_vs_main_top1']=response['numeric_given_anchor']['top1']-response['main_category']['top1']
    return response


def deployment(feeds,mask,coef,beta,alpha=None):
    b=[];f=[];ii=[];yy=[];extra=[]
    for k in np.flatnonzero(mask):
        z,_,bs,y,items,_=feeds[k];p=np.exp(beta*(bs-bs.max()));p/=p.sum()
        mean=((p@z)-p[:,None]*z)/np.maximum(1-p[:,None],1e-10)
        extra.append((z*mean)@coef);b.append(bs);f.append(np.full(len(bs),k));ii.append(items);yy.append(y)
    b,f,ii,y,d=(np.concatenate(x) for x in [b,f,ii,yy,extra])
    base,top=ranked_metrics(b.astype('f4'),f,ii,y)
    grid=[]
    for x in SCALES:grid.append(float(ranked_metrics((b+x*d).astype('f4'),f,ii,y)[0].mean()))
    if alpha is None:alpha=SCALES[int(np.argmax(grid))]
    scores=(b+alpha*d).astype('f4');cur,top_new=ranked_metrics(scores,f,ii,y)
    official=official_scorer()(pl.DataFrame(dict(feed_id=f,target=y,score=scores)))['ndcg']
    np.testing.assert_allclose(official,cur.mean(),atol=1e-12,rtol=0)
    return dict(feeds=len(base),incumbent=float(base.mean()),ndcg=float(cur.mean()),delta=float((cur-base).mean()),chosen_scale=alpha,
                fixed_scale1_delta=float(grid[SCALES.index(1.)]-base.mean()),calibration_grid=grid,first_repaired=int(((y[top]==0)&(y[top_new]>0)).sum()),
                first_harmed=int(((y[top]>0)&(y[top_new]==0)).sum()))


def run(cmd):
    feeds,mask,uid,clock=data()
    if cmd=='fit':
        fit=conditional_rows(feeds,mask['fit']);w0=fit_cond(fit,slice(0,7));w=fit_cond(fit,slice(None))
        betas={str(strict):null_fit(feeds,mask['fit'],strict) for strict in [False,True]}
        cal=reveal(conditional_rows(feeds,mask['cal']),w0,w)
        deploy=deployment(feeds,mask['cal'],w[7:],w0[0])
        save('frozen.json',dict(baseline_sha256=json.loads((HERE/'baseline.json').read_text())['baseline_sha256'],beta=betas,main=w0.tolist(),conditional=w.tolist(),reveal_cal=cal,deployment_cal=deploy,
             source_sizes={k:int(v.sum()) for k,v in mask.items()},fitted_multi=fit[6].max().item()+1))
        print('FROZEN',betas,cal['scale'],deploy['chosen_scale'],flush=True);return
    spec=json.loads((HERE/'frozen.json').read_text());assert spec['baseline_sha256']==json.loads((HERE/'baseline.json').read_text())['baseline_sha256'];w0=np.array(spec['main']);w=np.array(spec['conditional'])
    result={}
    for which in ['early','late']:
        m=mask[which];r={}
        for strict in [False,True]:
            null=null_measure(feeds,m,strict,spec['beta'][str(strict)],SEED+int(strict)+(which=='late')*100)
            r['rank8_category' if strict else 'rank8']=null
        r['category_decomposition']=category_decomposition(feeds,m,spec['beta']['False'])
        multi=np.array([v[3].sum()>=2 for v in feeds]);keep=np.flatnonzero(m&multi)
        order=keep[np.lexsort((keep,clock[keep]))]
        unique_u=set();first=[]
        for index in order:
            person=int(uid[index])
            if person>0 and person in unique_u:continue
            first.append(index)
            if person>0:unique_u.add(person)
        dedup=np.zeros_like(m);dedup[first]=True
        check=null_measure(feeds,dedup,True,spec['beta']['True'],SEED+990+(which=='late'))
        r['known_buyer_sensitivity']=dict(original_multi=len(keep),first_multi_per_live_known_uid_and_all_anonymous=len(first),anonymous_first_rows=int((uid[first]<=0).sum()),
           strict_null_excess=check['excess'],strict_conditional_one_sided_p=check['conditional_one_sided_p'])
        r['revealed']=reveal(conditional_rows(feeds,m),w0,w,spec['reveal_cal']['scale'])
        r['deployment']=deployment(feeds,m,w[7:],w0[0],spec['deployment_cal']['chosen_scale'])
        result[which]=r;print(which,{k:(v['excess'],v['conditional_one_sided_p']) for k,v in r.items() if 'excess' in v},r['revealed']['increment_vs_main_ndcg'],r['deployment']['delta'],flush=True)
    save('results.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['fit','audit']);run(p.parse_args().mode)

"""Test earlier exact and vector-generalized catalogue demand against the exact frozen two-seed release."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from scipy.optimize import minimize
from .source import HERE,WORK,RAW_VAL
from .dense import Catalogue,ARMS,train,predict
from ..organic_choices.evaluate import baselines
from ..choice_expert.evaluate import components,centered,ranked_metrics,official_scorer
from experiments.target_039.learner.fit import FIT_END,TUNE_END


def get(cat,k,ix,ok,period):
    return np.where(ok,cat.get(k,ix,period),0.)


def exact(cat,items,categories,period=2):
    ix,ok=cat.positions(items)
    def vals(k,t=period):return get(cat,k,ix,ok,t)
    def gen(t):
        return np.log((vals('matched_type',t)+8)/(vals('expected_type',t)+8))
    def residual(arm,t):
        k='matched_actual' if arm=='real' else 'matched_permuted'
        return np.clip(np.log((vals(k,t)+8)/(vals('expected_actual',t)+8))-gen(t),-4,4)
    c=np.asarray(cat.data['cat']).astype(np.int32)
    eligible=(c>=0)
    counts=[];gcat=c[eligible]
    for k in ['type1','actual']:
        a=cat.data[k][0].astype(float) if period==0 else cat.data[k][0].astype(float)+cat.data[k][1]
        counts.append(np.bincount(gcat,weights=a[eligible],minlength=128))
    prob=(counts[1]+3)/(counts[0]+6)
    prior=prob[categories.astype(np.int32)]
    history=vals('hist');ey=vals('expected_actual');et=vals('expected_type')
    if period==2:
        history_trend=np.log1p(vals('type1',1))-np.log1p(vals('type1',0))
        inventory_trend=np.log1p(vals('shows',1))-np.log1p(vals('shows',0))
        generic_trend=gen(1)-gen(0)
    else:
        history_trend=inventory_trend=generic_trend=np.zeros(len(items))
    common=np.column_stack((np.log1p(history),np.log1p(vals('shows')),np.log1p(vals('type1')),np.log1p(et),
                np.clip(gen(period),-4,4),prior,history_trend,inventory_trend,np.clip(generic_trend,-4,4))).astype(np.float32)
    arms={}
    for arm,k in [('real','actual'),('shuffled','permuted')]:
        actual=vals(k)
        frac=np.log((actual+6*prior)/(vals('type1')+6))-np.log(prior)
        r=residual(arm,period)
        trend=residual(arm,1)-residual(arm,0) if period==2 else np.zeros(len(items))
        arms[arm]=np.column_stack((r,np.clip(frac,-4,4),np.clip(trend,-4,4),r*(ey>2),np.clip(frac,-4,4)*(history>4))).astype(np.float32)
    return common,arms,vals('actual')==0


def cal(anchor,x,y,feed,fit,mean,scale):
    X=np.column_stack((anchor,(x-mean)/scale))
    xx=X[fit];yf=y[fit].astype(float);st,n=components(feed[fit])
    yf/=np.repeat(np.add.reduceat(yf,st),n)
    def loss(w):
        score=xx@w
        ex=np.exp(score-np.repeat(np.maximum.reduceat(score,st),n))
        pr=ex/np.repeat(np.add.reduceat(ex,st),n)
        return -yf@np.log(pr.clip(1e-100))/len(st)+.01*(w[1:]@w[1:]),xx.T@(pr-yf)/len(st)+np.r_[0.,.02*w[1:]]
    opt=minimize(loss,np.r_[1.,np.zeros(x.shape[1])],jac=True,method='L-BFGS-B',bounds=[(.05,6)]+[(None,None)]*x.shape[1])
    assert opt.success,opt.message
    return X@opt.x,opt.x.tolist()


def pair_scores(feed,y,cat,f2,cold,scores):
    st,n=components(feed);quality={}
    for name,s in scores.items():
        count=0;tot=0.;macro=[];cold_n=0;cold_sum=0.
        for a,k in zip(st,n):
            l=slice(a,a+k);p=y[l].astype(bool);cc=cat[l];ff=f2[l];z=s[l];co=cold[l]
            qual=(cc[p,None]==cc[~p])&(ff[p,None]==ff[~p])
            if qual.any():
                gap=z[p,None]-z[~p]
                correct=(gap>0)+.5*(gap==0)
                tot+=float(correct[qual].sum());count+=int(qual.sum());macro.append(float(correct[qual].mean()))
                unseen=qual&co[p,None]&co[~p]
                cold_n+=int(unseen.sum());cold_sum+=float(correct[unseen].sum())
        quality[name]={'comparable_pairs':count,'feeds':len(macro),'feed_macro_accuracy':float(np.mean(macro)) if macro else None,
                       'both_no_origin_evidence_pairs':cold_n,'both_no_origin_evidence_accuracy':cold_sum/cold_n if cold_n else None}
    return quality


def main():
    cat=Catalogue();models=train(cat,2)
    raw,fit,_,prev,receipt=baselines();orig=prev['choice_release']
    meta=(pl.scan_parquet(str(RAW_VAL/'impressions/*.parquet'))
          .select('feed_id','item_id','item_id__embedding_idx','category_id','f2','target')
          .explode('item_id','item_id__embedding_idx','category_id','f2','target').sort('feed_id','item_id').collect())
    np.testing.assert_array_equal(meta['feed_id'],raw['feed_id']);np.testing.assert_array_equal(meta['item_id'],raw['item_id'])
    np.testing.assert_array_equal(meta['target'],raw['target'])
    f,i,y,t=(raw[k].to_numpy() for k in ['feed_id','item_id','target','timestamp'])
    cc=meta['category_id'].to_numpy(); bucket=np.minimum(9,(10*meta['f2'].to_numpy()).astype(int))
    common,arms,cold=exact(cat,i,cc)
    dense=predict(models,RAW_VAL,meta['item_id__embedding_idx'].to_numpy(),cc)
    cm=np.column_stack((common,dense['general']))
    xm=cm[fit].mean(0,dtype=float);xs=cm[fit].std(0,dtype=float).clip(.07)
    scores={'release':orig,'public_predecessor':prev['public_predecessor'],'dense_general':dense['general']}
    weights={};scores['common'],weights['common']=cal(orig,cm,y,f,fit,xm,xs)
    extra={arm:np.column_stack((arms[arm],dense[arm]-dense['general'])).astype(np.float32) for arm in ['real','shuffled']}
    pooled=np.concatenate([extra[k][fit] for k in extra]);m=pooled.mean(0,dtype=float);sd=pooled.std(0,dtype=float).clip(.07);del pooled
    for arm in ['real','shuffled']:
        x=extra[arm]
        scores['dense_'+arm]=dense[arm]
        for part,choose in [('full',np.arange(x.shape[1])),('dense_component',[-1]),('exact_component',np.arange(x.shape[1]-1))]:
            mat=np.column_stack((cm,x[:,choose]));key=part+'_'+arm
            scores[key],weights[key]=cal(orig,mat,y,f,fit,np.r_[xm,m[choose]],np.r_[xs,sd[choose]])
        starts,sizes=components(f)
        delta=centered(scores['full_'+arm]-scores['common'],starts,sizes)
        scores['cold_only_'+arm]=scores['common']+np.where(cold,delta,0.)
    # After the primary experiment, isolate the direct source model from any nuisance refit.
    # Only identity, unit and the two single-channel calibrations differ from the frozen release.
    for mode in ['candidate_quality','source_excess']:
        simple={arm:dense[arm]-(dense['general'] if mode=='source_excess' else 0) for arm in extra}
        pool=np.concatenate([v[fit] for v in simple.values()])
        for arm,v in simple.items():
            key=mode+'_'+arm
            scores[key],weights[key]=cal(orig,v[:,None],y,f,fit,[pool.mean(dtype=float)],[pool.std(dtype=float).clip(.07)])
    judge=official_scorer();out={'old_OOF_fit_feeds':int(np.unique(f[fit]).size),'coefficients':weights,'waves':{}}
    for w,msk in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        frame=raw.filter(msk).select('feed_id','target')
        ff=f[msk];ii=i[msk];yy=y[msk];nd={};top={}
        summary={}
        for k,s in scores.items():
            v=s[msk].astype(np.float32);nd[k],top[k]=ranked_metrics(v,ff,ii,yy)
            ref=judge(frame.with_columns(pl.Series('score',v,dtype=pl.Float32)))
            np.testing.assert_allclose(ref['ndcg'],nd[k].mean(),atol=1e-12,rtol=0)
            summary[k]={'full_NDCG':float(nd[k].mean()),'positive_at_one':int(yy[top[k]].sum())}
        for k,tag in [('release','add_personal_vs_intrinsic'),('public_predecessor','incumbent')]:
            a=receipt['waves'][w]['metrics'][tag]
            np.testing.assert_allclose(a['ndcg'],summary[k]['full_NDCG'],atol=1e-12,rtol=0)
            assert a['top1_positives']==summary[k]['positive_at_one']
        comparisons=[('full_real','release'),('full_real','common'),('full_real','full_shuffled'),
                     ('dense_real','dense_shuffled'),('dense_real','dense_general'),
                     ('dense_component_real','dense_component_shuffled'),('exact_component_real','exact_component_shuffled'),
                     ('cold_only_real','common'),('cold_only_real','cold_only_shuffled'),
                     ('candidate_quality_real','release'),('candidate_quality_real','candidate_quality_shuffled'),
                     ('source_excess_real','release'),('source_excess_real','source_excess_shuffled')]
        stats={}
        for a,b in comparisons:
            diff=nd[a]-nd[b];ta=yy[top[a]];tb=yy[top[b]]
            stats[a+'_minus_'+b]={'delta':float(diff.mean()),'improved_feeds':int((diff>1e-12).sum()),'degraded_feeds':int((diff< -1e-12).sum()),
                    'first_fixed':int(((ta==1)&(tb==0)).sum()),'first_spoiled':int(((ta==0)&(tb==1)).sum())}
        pairs=pair_scores(ff,yy,cc[msk],bucket[msk],cold[msk],{k:scores[k][msk] for k in ['dense_general','dense_real','dense_shuffled','release']})
        out['waves'][w]={'scores':summary,'comparisons':stats,'matched_category_and_f2_decile':pairs,
                         'no_known_prior_source11_share':float(cold[msk].mean())}
        print(w,stats,flush=True)
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':main()

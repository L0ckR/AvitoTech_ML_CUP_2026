"""Score actual anonymous-code escalation after known earlier type 1 on the same listing."""
import json
import numpy as np
import polars as pl
from scipy.special import logit
from .data import HERE,WORK,NAMES
from ..exact_covisits.recent.evaluate import arrays
from ..exact_covisits.recent.release import apply
from ..exact_covisits.recent.data import HERE as RECENT,WORK as BANK
from ..cross_category_audience.evaluate import combine
from ..choice_expert.evaluate import FIT_END,TUNE_END,BINS,components,ranked_metrics,official_scorer,transfer,centered
from ..organic_choices.evaluate import baselines


def conversion_features(raw,category):
    data=dict(zip(NAMES,raw.T.astype(float)))
    features={'buyers':np.log1p(data['buyers']), 'low_events':np.log1p(data['low_events']),
              'eligible':np.log1p(data['eligible']),'later_events':np.log1p(data['later_events'])}
    def prior_rate(pos,den):
        a=np.bincount(category,weights=pos);n=np.bincount(category,weights=den)
        global_rate=a.sum()/n.sum()
        return ((a+100*global_rate)/(n+100))[category].clip(.0001,.9999)
    for name,den in [('eligible','buyers_with_low'),('higher_any','buyers'),('conversion','eligible'),('permuted','eligible')]:
        a=data[name];n=data[den];prior=prior_rate(a,n)
        posterior=((a+8*prior)/(8+n)).clip(1e-6,1-1e-6)
        features[name+'_logit']=logit(posterior)-logit(prior)
        features[name+'_present']=(a>0).astype(float)
    features['ordered_rate_difference']=features['conversion_logit']-features['permuted_logit']
    features['presence_difference']=features['conversion_present']-features['permuted_present']
    return features


def rescored(base,features,w,f):
    st,sz=components(f)
    x=np.column_stack((base,*[centered(a.astype(float),st,sz)/scale for a,scale in zip(features,w['scale'])]))
    return (x@w['coef']).astype('f4')


def compare_full(scores,xraw,ii,f,y,t,bins,judge):
    out={}
    for name,keep in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,item,yy=f[keep],ii[keep],y[keep];st,n=components(ff)
        nd={};top={};rank={}
        for k,s in scores.items():
            v=s[keep];nd[k],top[k]=ranked_metrics(v,ff,item,yy)
            off=judge(pl.DataFrame({'feed_id':ff,'target':yy,'score':v}))['ndcg']
            np.testing.assert_allclose(nd[k].mean(),off,atol=1e-12,rtol=0)
            order=np.lexsort((item,yy,-v,ff));rp=np.empty(len(v),'i4')
            rp[order]=np.arange(len(v))-np.repeat(st,n)+1;rank[k]=rp
        def compare(a,b):
            diff=nd[a]-nd[b];x0=yy[top[a]]>0;x1=yy[top[b]]>0
            r0=rank[a];r1=rank[b];d10=(r0<=10)&(r1>10);o10=(r0>10)&(r1<=10)
            return {'delta_ndcg':float(diff.mean()),'delta_public_length':transfer(diff,n,bins),'helped':int((diff>1e-12).sum()),
                    'harmed':int((diff< -1e-12).sum()),'top1_fixed':int((x0&~x1).sum()),'top1_lost':int((~x0&x1).sum()),
                    'positive_top10_entered':int(yy[d10].sum()),'positive_top10_displaced':int(yy[o10].sum())}
        contrasts={k+'_vs_two_banks':compare(k,'two_banks') for k in scores if k!='two_banks'}
        for k in ('exposures','higher_any','shuffled'):contrasts['conversion_vs_'+k]=compare('conversion',k)
        coverage={}
        for tag,mask in [('observed',xraw[:,0]>0),('repeated_after_type1',xraw[:,3]>0),('converted',xraw[:,5]>0),
                         ('observed_unordered_higher',xraw[:,7]>0),('conversion_differs_from_shuffled',xraw[:,5]!=xraw[:,6]),
                         ('converted_with_permutable_controls',xraw[:,8]>0)]:
            z=mask[keep];coverage[tag]={'candidate_rows':int(z.sum()),'feeds':int(np.maximum.reduceat(z,st).sum()),
                                       'positives':int(yy[z].sum()),'rank31plus_positives':int((z&(yy>0)&(rank['two_banks']>=31)).sum())}
        out[name]={'feeds':len(st),'candidate_rows':len(yy),'ndcg':{k:float(q.mean()) for k,q in nd.items()},'coverage':coverage,'contrasts':contrasts}
    return out


def main():
    raw,fit,_,baseline,_=baselines();f,ii,y,t=(raw[k].to_numpy() for k in ['feed_id','item_id','target','timestamp'])
    keys,old,recent=arrays('val');assert keys.cast(raw.select('feed_id','item_id').schema).equals(raw.select('feed_id','item_id'))
    bank_w=json.loads((RECENT/'results.json').read_text())['weights']['two_weights']
    lag=[np.fromfile(BANK/('lag-'+k)/'flags.bin',dtype='u1').reshape(-1,2)[:,0].astype(bool) for k in ('old','recent')]
    terms=np.load(WORK/'terms.npy');cat=np.load(WORK/'category.npy')
    mapped=np.searchsorted(terms,ii);assert np.all(terms[mapped]==ii)
    bank=np.load(WORK/'counts.npy',mmap_mode='r')
    assert bank.shape==(3,2,len(terms),10)
    base_features=['buyers','low_events','eligible','later_events','eligible_logit']
    unordered=base_features+['higher_any_present','higher_any_logit']
    groups={'exposures':base_features,'higher_any':unordered,'conversion':unordered+['conversion_present','conversion_logit'],
            'shuffled':unordered+['permuted_present','permuted_logit'],'conversion_only':['conversion_present','conversion_logit'],
            'conversion_minus_shuffle':['presence_difference','ordered_rate_difference']}
    weights={};results={};bins=json.loads(BINS.read_text())['bins'];judge=official_scorer()
    for p,(period,flags) in enumerate([('full',(old,recent)),('lag',lag)]):
        base=apply(baseline['choice_release'],*flags,f,bank_w)
        table=bank[p].sum(axis=0,dtype='i4')
        features={k:v[mapped] for k,v in conversion_features(table,cat).items()}
        scores={'two_banks':base}
        for k,columns in groups.items():
            sig=[features[v] for v in columns]
            if p==0:
                scores[k],weights[k]=combine(base.astype(float),sig,y,fit,f)
                np.testing.assert_array_equal(scores[k],rescored(base,sig,weights[k],f))
            else:scores[k]=rescored(base,sig,weights[k],f)
        results[period]=compare_full(scores,table[mapped],ii,f,y,t,bins,judge)
        for wave,v in results[period].items():
            print(period,wave,{k:round(v['contrasts'][k]['delta_ndcg'],7) for k in ['exposures_vs_two_banks','higher_any_vs_two_banks',
                       'conversion_vs_two_banks','conversion_vs_higher_any','conversion_vs_shuffled']},flush=True)
    summary={'fit_feeds':int(np.unique(f[fit]).size),'inputs':groups,'weights':weights,'waves':results}
    (HERE/'results.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':main()

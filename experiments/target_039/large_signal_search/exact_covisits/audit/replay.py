"""Independent temporal calibration, conditional permutation and per-rank accounting on official slates."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from ..data import SHARED,WORK
from ...choice_expert.evaluate import FIT_END,TUNE_END,BINS
from ...organic_choices.evaluate import baselines

HERE=Path(__file__).resolve().parent

def groups(f):
    s=np.flatnonzero(np.r_[True,f[1:]!=f[:-1]]);return s,np.diff(np.r_[s,len(f)])

def fit(b,x,y,f,mask):
    b=b[mask].astype('f8');x=x[mask].astype('f8');y=y[mask].astype('f8');f=f[mask]
    st,ns=groups(f); ss=lambda v:np.add.reduceat(v,st); tile=lambda v:np.repeat(v,ns)
    x-=tile(ss(x)/ns);scale=x.std().clip(.0001);x/=scale
    y/=tile(ss(y));a=np.column_stack([b,x]);w=np.array([1.,0.]);vweight=.01*len(st)
    for j in range(20):
        z=a@w;e=np.exp(z-tile(np.maximum.reduceat(z,st)));p=e/tile(ss(e));g=a.T@(p-y)+np.array([0.,vweight*w[1]])
        m=np.column_stack([ss(p*b),ss(p*x)]);H=(a*p[:,None]).T@a-m.T@m+np.diag([0,vweight]);step=np.linalg.solve(H,g);w-=step
        if abs(step).max()<1e-10:break
    return dict(base=float(w[0]),expert_standardized=float(w[1]),scale=scale,logit_bonus=float(w[1]/(w[0]*scale)))

def interp(x,f,w):
    st,ns=groups(f);cen=x-np.repeat(np.add.reduceat(x.astype('f8'),st)/ns,ns)
    return (w['base']*w.get('base_factor',1)*base+w['expert_standardized']*cen/w['scale']).astype('f4')

def gains(z,f,y,i):
    st,n=groups(f);order=np.lexsort((i,y,-z.astype('f4'),f));p=np.empty(len(z),'i4');p[order]=np.arange(len(f))-np.repeat(st,n)+1
    d=1/np.log2(1+np.arange(1,n.max()+1));ideal=np.r_[0.,d.cumsum()][np.add.reduceat(y,st).astype(int)]
    amount=d[p-1]*y/np.repeat(ideal,n);return p,np.add.reduceat(amount,st),amount

def public_weight(z,n,bins):return sum(q['public_weight']*z[(n>=q['lo'])&(n<=q['hi'])].mean() for q in bins if q['public_weight']>0)

def wave_metrics(mask,name,flag,cflag,degree,cat,f,y,i,source,wrong,bins,alternatives,frozen):
    f,y,i,x,cat,deg,b,cs=[a[mask] for a in (f,y,i,flag,cat,degree,base,cflag)]
    st,n=groups(f);rank,old,orig=gains(b,f,y,i);p,now,part=gains(source[mask],f,y,i)
    delta=now-old;diff=part-orig; deep=(rank>30)&(y>0)
    is_no=(np.minimum.reduceat(np.where(y>0,rank,rank.max()+1),st)>30)
    positive=(y>0)&x; oldfirst=(rank==1)&(y>0);newfirst=(p==1)&(y>0);vote=lambda v:public_weight(v,n,bins)
    def groupdelta(q):return {'raw':float(q.mean()),'public_mix':float(vote(q))}
    def details():
        return dict(ndcg_baseline=old.mean(),ndcg_actual=now.mean(),delta=groupdelta(delta),supported_rows=int(x.sum()),supported_positives=int(positive.sum()),deep_positives=int(deep.sum()),deep_covered=int(np.sum(deep&x)),deep_to_top30=int(np.sum(deep&(p<=30))),top30_to_deep=int(np.sum((y>0)&(rank<=30)&(p>30))),deep_to_top10=int(np.sum(deep&(p<=10))),deep_advanced=int(np.sum(deep&(p<rank))),deep_worsened=int(np.sum(deep&(p>rank))),deep_contribution=groupdelta(np.add.reduceat(diff*deep,st)),shallow_contribution=groupdelta(np.add.reduceat(diff*~deep,st)),feeds_with_all_positives_deep=int(is_no.sum()),such_feeds_with_any_covered_positive=int((is_no&np.maximum.reduceat(positive,st)).sum()),such_feeds_repaired=int((is_no&np.maximum.reduceat((y>0)&(p<=30),st)).sum()),first_fixed=int(np.sum(np.maximum.reduceat(newfirst,st)&~np.maximum.reduceat(oldfirst,st))),first_damaged=int(np.sum(np.maximum.reduceat(oldfirst,st)&~np.maximum.reduceat(newfirst,st))),improved=int((delta>1e-12).sum()),harmed=int((delta< -1e-12).sum()))
    result=details();other=gains(wrong[mask],f,y,i)[1];result['wrong_buyer_flag']=groupdelta(other-old);result['actual_minus_wrong_buyer']=groupdelta(now-other);result['alternatives']={k:groupdelta(gains(v[mask],f,y,i)[1]-old) for k,v in alternatives.items()}
    result['short_only_no_refit']=groupdelta(np.where(n<=50,delta,0.))
    # Permute within identical feed, category, degree bin and local rank range. Both degree and rank precede outcomes.
    rank_bin=np.searchsorted([2,5,10,20,40,80,160,320],rank)
    deg_bin=np.searchsorted([0,1,2,4,8,16,32,64,128,256],deg)
    category_and_degree=(f.astype('i8')*64+cat)*12+deg_bin
    def placebo(key):
        idx=np.argsort(key,kind='stable');gg,ss=groups(key[idx])
        cov=np.add.reduceat(x[idx].astype(int),gg);var=np.repeat((cov>0)&(cov<ss),ss);use=idx[var]
        prevalence= cov/ss
        # Expected selected targets under within-stratum random assignment, exactly without draws.
        expected=float((np.repeat(prevalence,ss)*y[idx]).sum());eligible=y[use].sum(dtype=np.int64)
        report={'eligible_candidates':len(use),'eligible_positives':int(eligible),'covered_positives_actual':int(np.sum(x*y)),'covered_positives_expected':expected,'excess':float(np.sum(x*y)-expected)}
        rng=np.random.default_rng(87191);place=[];short_place=[];means=np.repeat(np.add.reduceat(x.astype(float),st)/n,n)
        for run in range(16):
            src=np.lexsort((rng.random(len(x)),key));control=x.copy();control[idx]=x[src]
            # Check equal prevalence in every stratum; preserve the true source's frozen coefficient.
            assert np.array_equal(cov,np.add.reduceat(control[idx].astype(int),gg))
            shuffled_score=(frozen['base']*b+frozen['expert_standardized']*(control-means)/frozen['scale']).astype('f4')
            placebo=gains(shuffled_score,f,y,i)[1]
            place.append((float((now-placebo).mean()),float(vote(now-placebo))))
            short_place.append(float((now-placebo)[n<=50].mean()))
        report['actual_minus_placebo_mean_raw_and_public']=np.mean(place,axis=0).tolist()
        report['permutation_range_raw_and_public']=[np.min(place,axis=0).tolist(),np.max(place,axis=0).tolist()]
        report['actual_minus_placebo_on_short']=float(np.mean(short_place))
        return report
    result['conditional']=placebo(category_and_degree*12+rank_bin)
    result['same_category_and_degree']=placebo(category_and_degree)
    result['by_length']=[]
    for lo,hi in [(1,50),(51,119),(120,10000)]:
        sel=(n>=lo)&(n<=hi);result['by_length'].append(dict(lo=lo,hi=hi,feeds=int(sel.sum()),delta=float(delta[sel].mean())))
    return result

def main():
    global base,weights
    rr,fitmask,_,bas,receipt=baselines();base=bas['choice_release'].astype('f8')
    src=pl.read_parquet(SHARED/'query.parquet');ok=(src['wave']=='v').to_numpy();frame=src.filter(pl.Series(ok))
    tab=np.memmap(WORK/'scores.bin',mode='r',dtype='f4',shape=(len(src),2,7))[ok];f,i,y,t=[rr[c].to_numpy() for c in ['feed_id','item_id','target','timestamp']];cat=frame['category_id'].to_numpy().astype(int);c=(tab[:,0,1]>0);d=(tab[:,1,1]>0);degree=tab[:,0,0]
    assert frame.select('feed_id','item_id','target').cast(rr.select('feed_id','item_id','target').schema).equals(rr.select('feed_id','item_id','target'))
    st,n=groups(f);times=t[st][fitmask[st]];half=int(np.median(times));weights={}
    for name,take in [('all',fitmask),('first_half',fitmask&(t<=half)),('second_half',fitmask&(t>half))]:weights[name]=fit(base,c,y,f,take)
    wrong=fit(base,d,y,f,fitmask);real=interp(c,f,weights['all']);ctrl=interp(d,f,wrong)
    archive=json.loads((HERE.parent/'results.json').read_text());rates=archive['coefficients']['any_witness'];compare=weights['all']
    assert abs(compare['logit_bonus']-rates['expert']/(rates['scale']*rates['base']))<1e-4
    frozen=dict(base=rates['base'],expert_standardized=rates['expert'],scale=rates['scale'])
    real=interp(c,f,frozen)
    alternatives={'independent_fit':interp(c,f,weights['all']),'early_fit_first_half':interp(c,f,weights['first_half']),'early_fit_second_half':interp(c,f,weights['second_half'])}
    for factor in [.5,1.5,2.]:alternatives[str(factor)]=interp(c,f,dict(weights['all'],expert_standardized=weights['all']['expert_standardized']*factor))
    bins=json.loads(BINS.read_text())['bins']
    output={'split_timestamp':half,'fit_timestamp_minmax':[int(times.min()),int(times.max())],'fit_groups':len(times),'early_half_groups':int((times<=half).sum()),'late_half_groups':int((times>half).sum()),'coef':weights,'foreign_coef':wrong,'waves':{}}
    for w,mask in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END),('pooled',t>FIT_END)]:
        r=wave_metrics(mask,w,c,d,degree,cat,f,y,i,real,ctrl,bins,alternatives,frozen);output['waves'][w]=r;print(w,r['delta'],r['deep_to_top30'],r['conditional'],flush=True)
        if w!='pooled':np.testing.assert_allclose(r['delta']['raw'],archive['official'][w]['variants']['any_witness']['delta'],atol=1e-12,rtol=0)
    (HERE/'ranking.json').write_text(json.dumps(output,indent=2)+'\n')

if __name__=='__main__':main()

"""Match distinct observed listing-topic choices on pre-choice context across day types."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit
from ..codebook import WORK
from ..model import calendar,TOPICS
HERE=Path(__file__).resolve().parent
PAIRS=HERE.parents[2]/'position_permutation/expand120/pairs.parquet'
FIRST=20708   # 12 September
MON=20710     # 14 September
FRI=20714     # 18 September
SAT=20715     # 19 September
OUT=WORK/'weekend'

def selected_roster():
    return pl.read_parquet(PAIRS)

def events(d):
    feed=d['feed_id'];n=d['size'];tri=d['tri'];h=d['h'].astype('i8')
    day,week,hour=calendar(d['timestamp'])
    side=((feed.astype('i8')*73147+93731)%1000003)%2
    r=np.arange(len(feed));pos=tri[:,0].astype('i8');neg=tri[r,1+side].astype('i8')
    a=np.minimum(pos,neg);b=np.maximum(pos,neg)
    positive_a=a==pos
    earlier_a=np.where(side==0,~positive_a,positive_a)
    offered=(d['supply']==a[:,None]).sum(1)-(d['supply']==b[:,None]).sum(1)
    key=((a*TOPICS+b)*2+earlier_a)
    key=(((key*8+h)*6+hour)*3+np.digitize(n,[51,120]))*3+np.sign(offered)+1
    keep=(tri.min(1)>=0)&(a<b)
    return dict(key=key,a=a,b=b,y=positive_a,day=day,week=week.astype(bool),hour=hour,h=h,valid=keep,feed=feed,size=n)

def pair(e,eligible,seed):
    r=np.flatnonzero(eligible&e['valid'])
    rng=np.random.default_rng(seed);k=e['key'][r]
    idx=r[np.lexsort((rng.random(len(r)),e['week'][r],k))]
    key=e['key'][idx];start=np.r_[0,np.flatnonzero(np.diff(key))+1];n=np.diff(np.r_[start,len(idx)])
    n_w=np.add.reduceat(e['week'][idx].astype('i4'),start);n_b=n-n_w
    count=np.minimum(n_w,n_b);z=np.arange(count.sum())-np.repeat(np.cumsum(count)-count,count)
    first=idx[np.repeat(start,count)+z];weekend=idx[np.repeat(start+n_b,count)+z]
    assert not e['week'][first].any() and e['week'][weekend].all()
    np.testing.assert_array_equal(e['key'][first],e['key'][weekend])
    return first,weekend


def fitted(e,pairs):
    weekday,weekend=pairs
    use=e['y'][weekday]!=e['y'][weekend];r=weekend[use];a=e['a'][r];b=e['b'][r]
    labels=e['y'][r].astype(float)
    # Each source match is unique. A swapped label removes the weekend identity while preserving all choices.
    def learn(y):
        a0=a//64;b0=b//64
        penalty=np.r_[np.full(54,15.),np.full(TOPICS,25.)]
        def objective(w):
            v=w[a0]-w[b0]+w[54+a]-w[54+b]
            err=expit(v)-y
            g=np.r_[np.bincount(a0,err,minlength=54)-np.bincount(b0,err,minlength=54),
                    np.bincount(a,err,minlength=TOPICS)-np.bincount(b,err,minlength=TOPICS)]
            return float(np.logaddexp(0.,(1-2*y)*v).sum()+.5*np.sum(penalty*w*w)),g+penalty*w
        res=minimize(objective,np.zeros(len(penalty)),jac=True,method='L-BFGS-B',options={'maxiter':250,'ftol':1e-12})
        assert res.success
        return wsum(res.x)
    def wsum(w):return w[54:]+np.repeat(w[:54],64)
    rng=np.random.default_rng(68433)
    return {'real':learn(labels),'shuffle':learn(np.where(rng.integers(0,2,len(r)),labels,1-labels))}

def evaluation(e,pairs,weights):
    b,w=pairs;discord=e['y'][b]!=e['y'][w]
    a=e['a'][w];c=e['b'][w];y=e['y'][w]
    ans={'matched':len(w),'distinct_keys':int(np.unique(e['key'][w]).size),'opposite_winners':int(discord.sum()),
         'same_category':int((a//64==c//64).sum()),'median_list_size_weekday_weekend':[float(np.median(e['size'][q])) if len(q) else None for q in [b,w]]}
    for name,v in weights.items():
        delta=v[a]-v[c]
        z=np.where(y,delta,-delta)
        def stat(sel):
            if not sel.any():return None
            value=z[sel]
            return dict(choices=len(value),accuracy=float(((value>0)+.5*(value==0)).mean()),
                        logloss=float(np.logaddexp(0,-value).mean()))
        ans[name]={'discordant':stat(discord),'discordant_same_category':stat(discord&(a//64==c//64)),
                   'all_weekend':stat(np.ones(len(w),bool))}
    return ans

def main():
    OUT.mkdir(exist_ok=True)
    with np.load(WORK/'source.npz') as d:e=events(d)
    roster=selected_roster()
    arr={k:np.isin(e['feed'],roster[k+'_feed_id'].to_numpy()) for k in ['selected','control']}
    exclude=arr['selected']|arr['control']
    plans=[('first',e['day']<FIRST,(e['day']>=FIRST)&(e['day']<=FRI)),
           ('second',e['day']<=MON,(e['day']>MON)&(e['day']>=20713)),('public',np.ones(len(e['day']),bool),None)]
    report={}
    for label,tr,te in plans:
        if label=='second':te&=e['day']<=SAT
        bp=pair(e,tr&~exclude,7156);weights=fitted(e,bp)
        report[label]={'fit':evaluation(e,bp,weights)}
        np.savez(OUT/(label+'.npz'),**weights)
        if te is None:continue
        for name,m in [('all',~exclude),('random_like',arr['selected']),('comparable_control',arr['control'])]:
            p=pair(e,te&m,14719)
            report[label][name]=evaluation(e,p,weights)
        # Is the effect stable when the two test arms are matched in a broader source?
        # Diagnostics by the actual weekend date, using the same previously frozen weights.
        b,w=pair(e,te&~exclude,14719)
        report[label]['held_weekend_dates']={str(day):evaluation(e,(b[e['day'][w]==day],w[e['day'][w]==day]),weights)
              for day in np.unique(e['day'][w])}
    (HERE/'matches.json').write_text(json.dumps(report,indent=2)+'\n')
    print({k:(v['fit']['matched'],v.get('all',{}).get('opposite_winners')) for k,v in report.items()},flush=True)

if __name__=='__main__':main()

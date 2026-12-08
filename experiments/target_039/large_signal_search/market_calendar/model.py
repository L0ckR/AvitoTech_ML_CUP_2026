"""Learn recurring offer and relative preference lifts from strictly older buyer snapshots."""
import json
import numpy as np
from scipy.special import expit,logit
from .codebook import HERE,WORK

TOPICS=54*64
HOURS=6
COHORTS=8
HOLD_START=1789516800  # 16 September 00:00 UTC.


def calendar(ts):
    local=ts.astype('i8')+10800
    day=local//86400
    phase=(local%86400)//14400
    weekend=(day+3)%7>=5
    return day,weekend.astype(int),phase


def shuffle(hours,day,h,rng):
    new=hours.copy()
    key=day*8+h
    for v in np.unique(key):
        take=np.flatnonzero(key==v)
        new[take]=rng.permutation(hours[take])
    return new


def smooth(a):
    return a+.5*(np.roll(a,-1,axis=2)+np.roll(a,1,axis=2))


def exposure(phase_slot,items,shape):
    valid=items>=0
    ix=(phase_slot[:,None]*TOPICS+items.astype('i4'))[valid]
    return np.bincount(ix,minlength=int(np.prod(shape))).reshape(shape).astype(float)


def distributions(d,sel,control=False):
    ts,h,tri,supply=[d[k][sel] for k in ['timestamp','h','tri','supply']]
    day,weekend,phase=calendar(ts)
    if control:
        phase=shuffle(phase,day,h,np.random.default_rng(71184))
    days,j=np.unique(day,return_inverse=True)
    dow=((days+3)%7>=5)
    shape=(len(days),COHORTS,HOURS,TOPICS)
    clock=(j*COHORTS+h)*HOURS+phase
    offers=exposure(clock,supply,shape)/supply.shape[1]
    eligible=tri.min(1)>=0
    wins=exposure(clock[eligible],tri[eligible,:1],shape)
    loss=exposure(clock[eligible],tri[eligible,1:],shape)/2
    # A day's exact topic mix and a cohort's traffic across clock hours set the null opportunity.
    amount=offers.sum(-1,keepdims=True)
    expected=offers.sum(2,keepdims=True)*amount/amount.sum(2,keepdims=True).clip(1)
    attempts=wins+loss
    pooled=(wins.sum((0,2))+.5)/(attempts.sum((0,2))+1)
    daily=(wins.sum(2,keepdims=True)+10*pooled[None,:,None,:])/(attempts.sum(2,keepdims=True)+10)
    ewin=attempts*daily;eloss=attempts-ewin
    def pool(a):
        return smooth(np.stack([a[dow==i].sum(0) for i in range(2)]))
    o,e,w,l,ew,el=map(pool,[offers,expected,wins,loss,ewin,eloss])
    # Shrink sparse cohort × hour × topic counts to the shared (cohort-adjusted) excess.
    global_supply=(o.sum(1,keepdims=True)+60)/(e.sum(1,keepdims=True)+60)
    supply_lift=np.log((o+20*global_supply)/(e+20))
    def odds(w,l,ew,el,k):
        return ((w+k)/(ew+k))/((l+k)/(el+k))
    global_choice=odds(*(v.sum(1,keepdims=True) for v in [w,l,ew,el]),30)
    root=np.sqrt(global_choice)
    choice_lift=np.log((w+10*root)/(ew+10))-np.log((l+10/root)/(el+10))
    wp,lp=w.sum(2),l.sum(2);m=wp+lp
    prior=(wp.sum(1,keepdims=True)+.5)/(m.sum(1,keepdims=True)+1)
    prior_choice=logit((wp+20*prior)/(m+20))
    source=o.sum(2);prior_offer=(source+0.01)/(source.sum(2,keepdims=True)+.01*TOPICS)
    return dict(offer=supply_lift.astype('f4'),choice=choice_lift.astype('f4'),
                prior_choice=prior_choice.astype('f4'),prior_offer=prior_offer.astype('f4'))


def lookup(m,key,dow,h,phase,topics):
    a=m[key]
    dd,hh,pp=(x.reshape((-1,)+(1,)*(topics.ndim-1)) for x in [dow,h,phase])
    ans=a[dd,hh,pp,topics.clip(0)] if a.ndim==4 else a[dd,hh,topics.clip(0)]
    return np.where(topics>=0,ans,0)


def check(d,held,models):
    day,dow,phase=calendar(d['timestamp'][held]);h=d['h'][held];t=d['tri'][held];e=t.min(1)>=0
    prior=lookup(models['real'],'prior_choice',dow,h,phase,t)
    off=d['supply'][held]
    def measure(scores):
        dif=scores[e,:1]-scores[e,1:]
        same=(t[e,:1]//64)==(t[e,1:]//64)
        pair=lambda sel:dict(n=int(sel.sum()),accuracy=float(((dif[sel]>0)+.5*(dif[sel]==0)).mean()),
                              logloss=float(np.logaddexp(0.,-dif[sel]).mean()))
        return dict(all=pair(np.ones_like(same)),same_category=pair(same),different_category=pair(~same))
    res={'static':measure(prior),'source_feeds':int(held.sum()),'triplets':int(e.sum()),'by_date':{}}
    actual={}
    for name,m in models.items():
        addition=lookup(m,'choice',dow,h,phase,t)
        scores=prior+addition
        src=measure(scores);actual[name]=scores
        # The prior row is a probability distribution. Re-normalization is required when adding log lifts.
        lb=np.log(m['prior_offer'].clip(1e-30))[:,:,None,:]
        from scipy.special import logsumexp
        normal=logsumexp(lb+m['offer'],axis=3)
        ls=lookup(m,'offer',dow,h,phase,off)-normal[dow,h,phase,None]
        src['held_offer_mean_logprob_gain_nats']=float(ls[off>=0].mean())
        res[name]=src
    for date in np.unique(day):
        for name in ['real','shuffle']:
            use=e&(day==date)
            if use.sum()<10:continue
            score=actual[name]
            dif=score[use,:1]-score[use,1:]
            res['by_date'].setdefault(str(date),{})[name]=dict(triplets=int(use.sum()),loss=float(np.logaddexp(0.,-dif).mean()))
    return res


def main():
    with np.load(WORK/'source.npz') as z:d={k:z[k] for k in z.files}
    go=d['timestamp']<HOLD_START;source={}
    for stage,sel in [('early',go),('full',np.ones(len(go),bool))]:
        models={n:distributions(d,sel,n=='shuffle') for n in ['real','shuffle']}
        if stage=='early':
            source=check(d,~go,models)
            counts={str(k):int(v) for k,v in zip(*np.unique(((d['timestamp'].astype('i8')+10800)//86400)[sel],return_counts=True))}
            source['days_in_early_fit']=counts
        else:
            for n,m in models.items():np.savez(WORK/f'{n}.npz',**m)
    (HERE/'held.json').write_text(json.dumps(source,indent=2)+'\n')
    print({k:v['all'] for k,v in source.items() if isinstance(v,dict) and 'all' in v},flush=True)

if __name__=='__main__':
    main()

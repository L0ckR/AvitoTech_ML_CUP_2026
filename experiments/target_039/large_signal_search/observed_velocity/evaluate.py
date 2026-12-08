"""Conditional true production choices and official whole-feed NDCG of returner-only corrections."""
import json
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit
from .data import WORK,HERE,CUT
from .choices import ANON
from ..organic_choices.evaluate import baselines
from ..choice_expert.evaluate import FIT_END,TUNE_END,calibration,components,ranked_metrics,official_scorer,BINS,transfer


def designs(d):
    v=lambda k:d[k].to_numpy().astype('f8');u,o,hh,hm,rho,days=[v(k) for k in ('current','old','histmax','histmean','rho','age')];rho=rho.clip(-1,1);age=np.log1p(days.clip(0,7))-np.log(3);mag=np.sqrt((1-rho**2).clip(1e-8));source=v('back');donor=v('foreign');personal=v('personal_center');two=v('two_prior');ordered=v('ordered_resid');pos=v('pos')
    base=np.column_stack([u,u*u,hh,hm,hh*hh,hh*u,age*u,*(v(k) for k in ANON),np.log1p(pos),1/(1+pos)])
    def state(s):return np.column_stack([s,s*age,s*mag,s*(rho-.85),s*u,s*hh,s**2])
    old=np.column_stack([o,o*age,o*(rho-.85),o**2,o*u,o*hh,u*(rho-.85)])
    cosine=np.column_stack([u,hh,hm,u*u,hh*u,hh**2])
    center=np.column_stack([state(personal),personal*two,ordered*two]);delta=np.column_stack([old,state(source)])
    return base,{'velocity':state(source),'donor':state(donor),'old_cosine':old,'old_plus_velocity':delta,'personal_mean':center,'present_cosines':cosine},(o-rho*u)/mag


def pairs(d):
    ff=d['feed_id'].to_numpy();y=d['target'].to_numpy();st,n=components(ff);assert np.all(np.add.reduceat(y,st)==1);positive=np.flatnonzero(y);negative=np.flatnonzero(~y.astype(bool));lp=np.repeat(positive,n-1);w=np.repeat(1/(n-1),n-1);assert np.all(ff[lp]==ff[negative]);return lp,negative,w


def fit_model(x,l,r,w):
    # Standardize pair differences. Equal total case weight for every feed.
    delta=x[l]-x[r];w=w/w.sum();scale=np.sqrt(w@(delta**2)).clip(.03);delta/=scale
    def fn(b):
        m=delta@b;return w@np.logaddexp(0,-m)+.0025*(b@b),delta.T@(-w*expit(-m))+.005*b
    sol=minimize(fn,np.zeros(delta.shape[1]),jac=True,method='L-BFGS-B',options={'gtol':1e-8,'ftol':1e-11,'maxiter':240});assert sol.success;return sol.x/scale


def source():
    d=pl.read_parquet(WORK/'train-choices.parquet');fit=d.filter(pl.col('timestamp')<CUT);held=d.filter(pl.col('timestamp')>=CUT);assert not len(np.intersect1d(fit['user_id'].to_numpy(),held['user_id'].to_numpy()))
    bl,cs,_=designs(fit);bh,hs,hidentity=designs(held);l,r,w=pairs(fit);L,R,W=pairs(held);f=held['feed_id'].to_numpy();nearly=(abs(held['current'].to_numpy()[L]-held['current'].to_numpy()[R])<=.015)&(abs(held['old'].to_numpy()[L]-held['old'].to_numpy()[R])<=.015)
    coeff={};scores={};checks={};delta={}
    for arm in ['base',*cs]:
        xl=bl if arm=='base' else (cs[arm] if arm=='present_cosines' else np.column_stack([bl,cs[arm]]));xh=bh if arm=='base' else (hs[arm] if arm=='present_cosines' else np.column_stack([bh,hs[arm]]));b=fit_model(xl,l,r,w);g=xh@b;edge=g[L]-g[R];scores[arm]=edge
        if arm!='base':coeff[arm]=b if arm=='present_cosines' else b[bl.shape[1]:]
        def stats(mask):
            wt=W[mask];wt=wt/wt.sum();e=edge[mask];return dict(pair_win=float(wt@((e>0)+.5*(e==0))),pair_nll=float(wt@np.logaddexp(0,-e)))
        checks[arm]={'all':stats(np.ones(len(W),bool)),'both_cosines_within_0015':stats(nearly)}
    result=dict(fit_buyers=fit['user_id'].n_unique(),held_buyers=held['user_id'].n_unique(),fit_pairs=len(w),held_pairs=len(W),conditioned_pairs=int(nearly.sum()),conditioned_feeds=int(np.unique(f[L[nearly]]).size),max_cosine_identity_error=float(np.max(abs(hidentity-held['back'].to_numpy()))),metrics=checks)
    (HERE/'choices.json').write_text(json.dumps(result,indent=2)+'\n');np.savez(WORK/'coefficients.npz',**coeff);print(result,flush=True)
    return coeff


def main():
    weights=source();raw,fit,anchor,bases,_=baselines();d=pl.read_parquet(WORK/'val-choices.parquet');keys=['feed_id','item_id'];assert not d.select(keys).is_duplicated().any();official_subset=raw.select(*keys,'target').join(d.select(*keys,'target'),on=keys,how='inner',suffix='_other');assert len(official_subset)==len(d) and np.all(official_subset['target'].to_numpy()==official_subset['target_other'].to_numpy())
    d=raw.select(keys).join(d.drop('target'),on=keys,how='left',validate='1:1',maintain_order='left');supported=d['age'].is_not_null().to_numpy();assert d['feed_id'].filter(supported).n_unique()==4239;d=d.fill_null(0);b,mat,ident=designs(d);f,i,y,t=[raw[k].to_numpy() for k in ('feed_id','item_id','target','timestamp')];st,sz=components(f);s0=bases['choice_release'].astype(float);scores={'choice_release':s0,'public_predecessor':bases['public_predecessor']};report={};arms={k:mat[k]@w for k,w in weights.items()};arms.update(raw_velocity=d['back'].to_numpy(),raw_old=d['old'].to_numpy(),raw_donor=d['foreign'].to_numpy());param={}
    for k,signal in arms.items():
        for name,a in [('choice_release',s0),('public_predecessor',anchor)]:
            dest=name+'_'+k;scores[dest],param[dest]=calibration(a,signal,y,f,fit&supported,st,sz);scores[dest][~supported]=scores[name][~supported]
    bins=json.loads(BINS.read_text())['bins'];judge=official_scorer();waves={}
    for wave,mask in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,yy,ii=f[mask],y[mask],i[mask];ss,nn=components(ff);eligible=supported[mask][ss];fr=pl.DataFrame({'feed_id':ff,'target':yy});nd,top={},{}
        for k,g in scores.items():
            nd[k],top[k]=ranked_metrics(g[mask],ff,ii,yy);official=judge(fr.with_columns(pl.Series('score',g[mask].astype('f4'))));np.testing.assert_allclose(official['ndcg'],nd[k].mean(),rtol=0,atol=1e-12)
        def compare(k,ref):
            diff=nd[k]-nd[ref];return dict(all=float(diff.mean()),supported=float(diff[eligible].mean()),public_mix=transfer(diff,nn,bins),top1_fixed=int(((yy[top[k]]>0)&(yy[top[ref]]==0)).sum()),top1_lost=int(((yy[top[k]]==0)&(yy[top[ref]]>0)).sum()))
        analysis={}
        for name in ('choice_release','public_predecessor'):
            for arm in arms:
                k=name+'_'+arm;analysis[k]=dict(ndcg=float(nd[k].mean()),vs_base=compare(k,name))
                if arm=='velocity':
                    for ref in ['donor','old_cosine','present_cosines']:analysis[k]['vs_'+ref]=compare(k,name+'_'+ref)
                if arm=='old_plus_velocity':analysis[k]['vs_old_cosine']=compare(k,name+'_old_cosine')
        waves[wave]=dict(feeds=len(nn),supported=int(eligible.sum()),median_prior_days=float(np.median(d['age'].to_numpy()[mask][ss][eligible])),baseline={k:float(nd[k].mean()) for k in ('choice_release','public_predecessor')},arms=analysis)
    report=dict(calibration_feeds=int(np.unique(f[fit&supported]).size),weights=param,waves=waves);(HERE/'ndcg.json').write_text(json.dumps(report,indent=2)+'\n');print({w:v['arms']['choice_release_velocity'] for w,v in waves.items()},flush=True)

if __name__=='__main__':main()

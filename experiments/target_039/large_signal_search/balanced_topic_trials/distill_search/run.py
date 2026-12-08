import json
from pathlib import Path
import numpy as np
import polars as pl
import optuna
import lightgbm as lgb
from scipy.optimize import minimize
from scipy.special import expit
from ..model import WORK,read,predict,expand
from ...organic_choices.evaluate import baselines
from ...choice_expert.evaluate import FIT_END,TUNE_END,components,ranked_metrics,official_scorer,BINS,transfer
from ...exact_covisits.recent.release import depths

HERE=Path(__file__).resolve().parent
TRIALS=30
def student(z):
    s=z[:,:,:18];h=z[:,:,18:58];hist=np.sign(h)*np.sqrt(abs(h))
    cat=(s[:,0,15]==s[:,1,15])[:,None,None]
    # All features are cheap, the same across arms and available without running the teacher.
    v=np.concatenate((s[:,:,:15],hist,hist[:,:,0:12]*s[:,:,11:12],hist[:,:,20:32]*cat),axis=2)
    return (v[:,0]-v[:,1]).astype('f4')
def objective_fit(data,p,arm):
    X,y,o,teacher,ww=data
    alpha=p.get('alpha',0.);temp=p.get('temperature',1.);reg=p['reg']
    q=expit((o+teacher[arm])/temp) if alpha else None
    def loss(coef):
        w,b=coef[:-1],coef[-1];s=X@w+o*b
        err=expit(s)-y;loss=np.logaddexp(0,s)-y*s
        if alpha:
            # Teacher entropy is constant with respect to the student parameters.
            loss=(1-alpha)*loss+alpha*temp**2*(np.logaddexp(0,s/temp)-q*s/temp)
            err=(1-alpha)*err+alpha*temp*(expit(s/temp)-q)
        grad=err*ww
        return ww@loss+reg*(w@w)+.01*(b-1)**2,np.r_[X.T@grad+2*reg*w,grad@o+.02*(b-1)]
    start=np.r_[np.zeros(X.shape[1]),1.]
    res=minimize(loss,start,method='L-BFGS-B',jac=True,bounds=[(None,None)]*(len(start)-1)+[(.12,6.)],
                 options={'maxiter':100,'ftol':3e-9,'gtol':3e-6,'maxcor':8})
    if not res.success:raise ValueError(res.message)
    return res.x[:-1]/res.x[-1]
def prep():
    train,z=read('randomized');val,v=read('val')
    raw,oo,_,_,_=baselines();rr=pl.read_parquet(WORK/'val/rows.parquet')
    assert raw.select('feed_id','item_id').equals(rr.select('feed_id','item_id').cast(raw.select('feed_id','item_id').schema))
    qs=train['q'].to_numpy();yy=train['won'].to_numpy().astype('f8');prior=train['offset'].to_numpy()
    x=student(z);w=student(v)
    rids=np.arange(len(z));s={k:predict(lgb.Booster(model_file=str(WORK/(k+'.txt'))),z,k,rids) for k in ['stock','real','sham']}
    ts=raw['timestamp'].to_numpy();ff,ii,y=[raw[k].to_numpy() for k in ('feed_id','item_id','target')];a,n=components(ff)
    row_q=rr['q'].to_numpy().astype('i8');nodes=rr['node'].to_numpy()
    pkey=val['q'].to_numpy().astype('i8')*4096+val['outer'].to_numpy()
    vkey=row_q*4096+nodes;ix=np.searchsorted(pkey,vkey).clip(max=len(pkey)-1)
    assert (np.diff(pkey)>0).all()
    index=np.where((nodes>=0)&(pkey[ix]==vkey),ix,-1)
    anchors=rr['base'].to_numpy()
    cuts=[int(np.quantile(ts[a][oo[a]],q)) for q in [.45,.62,.8]]
    uid=raw['user_id'].to_numpy()
    def fold(fit_end,hold,tag):
        hold_u=np.unique(uid[hold&(uid>0)])
        use=(train['timestamp'].to_numpy()<=fit_end)&~np.isin(train['user_id'].to_numpy(),hold_u)
        assert oo[np.searchsorted(ff,train['feed_id'].to_numpy()[use])].all()
        assert not np.intersect1d(train['user_id'].to_numpy()[use],hold_u).size
        count=np.bincount(qs[use],minlength=qs.max()+1);weights=1/count[qs[use]];weights/=weights.sum()
        scale=np.sqrt(np.average(x[use]**2,weights=weights,axis=0)).clip(.12)
        inputs=x[use].astype('f8')/scale
        local_ix=index[hold];targets=np.unique(local_ix[local_ix>=0])
        mapping=np.full(len(w)+1,-1,'i4');mapping[targets]=np.arange(len(targets))
        local=mapping[local_ix]
        hfeed,hitem,hy,hbase=ff[hold],ii[hold],y[hold],anchors[hold]
        starts,lens=components(hfeed);rank=1/np.log2(2+np.arange(lens.max()))
        count_positive=np.add.reduceat(hy.astype('i4'),starts)
        ideal=np.cumsum(rank)[count_positive.clip(1)-1];discount=rank[np.arange(len(hfeed))-np.repeat(starts,lens)]
        baseline,_=ranked_metrics(hbase,hfeed,hitem,hy)
        def calc(delta,sc,detail=False):
            tmp=np.r_[delta,0.];scores=(hbase.astype(float)+sc*tmp[local]).astype('f4')
            order=np.lexsort((hy,-scores,hfeed));ns=np.add.reduceat(hy[order]*discount,starts)/ideal
            ns[count_positive==0]=1.;dz=ns-baseline
            if not detail:return float(dz.mean())
            check=official_scorer()(pl.DataFrame(dict(feed_id=hfeed,target=hy,score=scores)))['ndcg']
            np.testing.assert_allclose(check,ns.mean(),rtol=0,atol=1e-12)
            _,top=ranked_metrics(scores,hfeed,hitem,hy);_,old=ranked_metrics(hbase,hfeed,hitem,hy)
            return dict(ndcg=float(ns.mean()),base=float(baseline.mean()),delta=float(dz.mean()),feeds=len(lens),
                        public_lengths=transfer(dz,lens,json.loads(BINS.read_text())['bins']),
                        top_fixed=int(((hy[top]==1)&(hy[old]==0)).sum()),top_lost=int(((hy[top]==0)&(hy[old]==1)).sum()))
        teacher={k:(s[k][use]-s['stock'][use]).astype('f8') for k in ['real','sham']}
        return dict(data=(inputs,yy[use],prior[use],teacher,weights),design=w[targets].astype('f8')/scale,
                    scale=scale,calc=calc,tag=tag,train_feeds=int(np.unique(qs[use]).size),validation_feeds=len(lens))
    inner=[fold(cuts[j],oo&(ts>cuts[j])&(ts<=cuts[j+1]),'inner'+str(j+1)) for j in [0,1]]
    audit=fold(cuts[2],oo&(ts>cuts[2]),'audit')
    early=fold(FIT_END,(ts>FIT_END)&(ts<=TUNE_END),'early');late=fold(FIT_END,ts>TUNE_END,'late')
    return inner,[audit,early,late],cuts
def main():
    inner,other,cuts=prep();optuna.logging.set_verbosity(optuna.logging.WARNING)
    fixed=dict(reg=.035,scale=.4,temperature=1.,alpha=.5)
    result={'optuna_version':optuna.__version__,'cuts':cuts,'splits':{k['tag']:{j:k[j] for j in ['train_feeds','validation_feeds']} for k in inner+other},
            'arms':{}}
    for arm in ['labels','real','sham']:
        preset=dict(fixed)
        if arm=='labels':preset={k:v for k,v in preset.items() if k not in ['temperature','alpha']}
        sampler=optuna.samplers.TPESampler(seed=541387,n_startup_trials=9)
        study=optuna.create_study(direction='maximize',sampler=sampler)
        study.enqueue_trial(preset);study.enqueue_trial(dict(preset,scale=0.))
        def run(f,p,detail=False):
            coef=objective_fit(f['data'],p,arm);signal=f['design']@coef
            return f['calc'](signal,p['scale'],detail)
        def score(trial):
            params=dict(reg=trial.suggest_float('reg',.001,1.0,log=True),scale=trial.suggest_float('scale',0.,2.5))
            if arm!='labels':params.update(alpha=trial.suggest_float('alpha',.005,.95,log=True),
                                          temperature=trial.suggest_float('temperature',.5,5.,log=True))
            vals=[run(f,params) for f in inner];trial.set_user_attr('inner_deltas',vals);return np.mean(vals)
        study.optimize(score,n_trials=TRIALS,show_progress_bar=False)
        best=study.best_params;print(arm,best,study.best_value,flush=True)
        receipt=dict(best=best,inner=float(study.best_value),
                  trials=[dict(trial=t.number,params=t.params,inner=t.user_attrs['inner_deltas'],value=t.value) for t in study.trials],
                  chosen={f['tag']:run(f,best,True) for f in other},default={f['tag']:run(f,preset,True) for f in other})
        result['arms'][arm]=receipt
        (HERE/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(arm,receipt['chosen'],flush=True)
if __name__=='__main__':main()

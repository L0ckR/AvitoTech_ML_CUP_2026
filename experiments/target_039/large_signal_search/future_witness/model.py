"""Does previously learnable similarity forecast genuinely new exact audience evidence?"""
import json
import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.special import expit
from scipy.stats import rankdata
from .data import HERE,WORK
from ..analog_witness.stage import WORK as ANALOG
from ..arrival_context.stage import WORK as ARRIVAL
from ..analog_witness.evaluate import flags,frozen
from ..exact_covisits.recent.release import apply
from ..exact_covisits.recent.data import HERE as EXACT
from ..choice_expert.evaluate import FIT_END,TUNE_END,components,ranked_metrics,official_scorer,BINS,transfer
from ..cross_category_audience.evaluate import combine
from ..organic_choices.evaluate import baselines

STAGES=['first','lag','recent']
STATIC=['category','sid','cos','p_cos','f1','f2','f3','f4','f5','p_f1','p_f2','p_f3','p_f4','p_f5',
        'history_count','depth','rec4','rec16','rec48','src1','type1','offered','size','choices']
def initial_flags():
    return [np.fromfile(WORK/k/'flags.bin',dtype='u1').reshape(-1,2)[:,0]>0 for k in ['old-first','first']]

def source(name,static,rank):
    flags0=initial_flags() if name=='first' else flags('val',name)
    analog=np.memmap(ANALOG/(name+'-val')/'scores.bin',dtype='f4',mode='r').reshape(-1,2,8)
    arrive=np.memmap(ARRIVAL/(name+'-val')/'scores.bin',dtype='f4',mode='r').reshape(-1,26)
    ptr=np.fromfile(ANALOG/(name+'-val')/'indptr.bin',dtype='i4');term=np.memmap(ARRIVAL/'val/term.bin',dtype='i4',mode='r')
    degree=np.where(term>=0,np.diff(ptr)[term.clip(0)],0)
    common=np.column_stack((static,rank,np.log1p(degree)))
    paths=np.memmap('/tmp/avito-collaborative-paths/'+name+'-val/paths.bin',dtype='f4',mode='r').reshape(-1,2,7)
    feat={}
    for label,j,positions in [('personal',0,(0,1,3)),('control',1,(2,2,4))]:
        a=analog[:,j]
        history_parts=[]
        for section in positions:
            m=arrive[:,1+section*5:6+section*5];h=m[:,0]
            history_parts.extend([np.log1p(h),*(m[:,k]/np.maximum(h,1) for k in range(1,5))])
        connections=paths[:,j]
        feat[label]=np.column_stack((np.log1p(connections[:,1:]),np.log1p(a[:,0]),np.log1p(a[:,1]),a[:,2],
              *(a[:,k]/np.maximum(a[:,0],1) for k in (3,4,5,6,7)),*history_parts)).astype('f4')
    return flags0,common.astype('f4'),feat

def design(z,k,m):
    common=z[1][m]
    if k=='anchor':return common
    return np.column_stack((common,z[2][k][m]))
def fit_model(x,y,w):
    spec=dict(objective='binary',num_threads=3,learning_rate=.065,num_leaves=23,lambda_l2=9,
              min_data_in_leaf=110,max_bin=80,verbosity=-1,force_col_wise=True,seed=77841)
    return lgb.train(spec,lgb.Dataset(x,label=y.astype('f4'),weight=w/w.mean(),categorical_feature=[0,1]),num_boost_round=115)

def proxy_eval(s,y,ff):
    st,sz=components(ff);nclick=np.add.reduceat(y.astype('i4'),st);chance=nclick>0
    out={}
    for k,z in s.items():
        logloss=np.logaddexp(0.,z)-y*z
        p=expit(z);idx=np.lexsort((np.arange(len(z)),-z,ff));top=idx[st]
        auc=(rankdata(z)[y].mean()-(y.sum()+1)/2)/(len(y)-y.sum())
        out[k]=dict(log_loss=float(logloss.mean()),auc=float(auc),at_top_among_feeds_with_positive=float(y[top[chance]].mean()),
                    true_future_flags_at_top=int(y[top].sum()),mean_probability=float(p.mean()))
    return dict(rows=len(y),positives=int(y.sum()),feeds=len(st),feeds_with_positive=int(chance.sum()),models=out)

def main():
    raw,keep,_,bases,_=baselines()
    fix=pl.read_parquet('/tmp/avito-outside-intent/marginal/val.parquet',columns=['feed_id','item_id',*STATIC]).sort('feed_id','item_id')
    assert raw.select('feed_id','item_id').equals(fix.select('feed_id','item_id').cast(raw.select('feed_id','item_id').schema))
    static=fix.select(STATIC).fill_null(-1).to_numpy().astype('f4');del fix
    f,t,i,y,u=[raw[k].to_numpy() for k in ['feed_id','timestamp','item_id','target','user_id']]
    a,n=components(f)
    half=int(np.median(t[a][keep[a]]))
    second=keep&(t>half)
    obs=u[(second|(t>FIT_END))&(u>0)]
    first=keep&(t<=half)&~((u>0)&np.isin(u,np.unique(obs)))
    assert not np.intersect1d(u[first&(u>0)],obs).size
    assert t[first].max()<t[second].min()<t[t>FIT_END].min()
    rank=bases['choice_release'];base_w=json.loads((EXACT/'submission.json').read_text())['calibration']
    z={k:source(k,static,rank) for k in STAGES}
    flags_old={k:z[k][0][0]|z[k][0][1] for k in STAGES}
    m=first&~flags_old['first'];target=z['lag'][0][1]
    w=1/np.repeat(n,n)[m].astype(float)
    outputs={}
    for k in ('anchor','control','personal'):
        clf=fit_model(design(z['first'],k,m),target[m],w)
        clf.save_model(str(WORK/(k+'.txt')))
        for stage in ('lag','recent'):
            rows=~flags_old[stage];out=np.zeros(len(f),'f4')
            out[rows]=clf.predict(design(z[stage],k,rows),raw_score=True,num_threads=3).astype('f4')
            outputs[(stage,k)]=out
    weights={};ndcgs={};wproxy={}
    judge=official_scorer();bins=json.loads(BINS.read_text())['bins']
    for wtime,mm in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        mask=mm&~flags_old['lag'];truth=z['recent'][0][1][mask]
        wproxy[wtime]=proxy_eval({k:outputs['lag',k][mask] for k in ['personal','anchor','control']},truth,f[mask])
    for stage in ('recent','lag'):
        s={k:outputs[stage,k] for k in ['anchor','personal','control']}
        missing=~flags_old[stage]
        baseline=apply(rank,*z[stage][0],f,base_w)
        extra={'real_residual':(s['personal']-s['anchor'])*missing,'control_residual':(s['control']-s['anchor'])*missing,
               'real_probability':expit(s['personal'])*missing,'global_probability':expit(s['anchor'])*missing,
               'real_minus_control':(s['personal']-s['control'])*missing}
        if stage=='lag':
            # This oracle uses independently observed later donors solely to inspect the value of the proxy.
            extra['oracle_later_witness']=(missing&z['recent'][0][1]).astype('f4')
        scores={'base':baseline};weights_stage={}
        for k,sig in extra.items():
            if stage=='recent' or k=='oracle_later_witness':
                scores[k],weights_stage[k]=combine(baseline.astype(float),[sig],y,second,f)
            else:scores[k]=frozen(baseline,[sig],f,weights[k])
        if stage=='recent':weights=weights_stage
        res={}
        for wave,mm in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
            ff,ii,yy=f[mm],i[mm],y[mm];st,ns=components(ff);nd={};top={}
            for k,sc in scores.items():
                nd[k],top[k]=ranked_metrics(sc[mm],ff,ii,yy)
                np.testing.assert_allclose(nd[k].mean(),judge(pl.DataFrame(dict(feed_id=ff,target=yy,score=sc[mm])))['ndcg'],atol=1e-12,rtol=0)
            def cmp(k,b):
                d=nd[k]-nd[b];return dict(delta=float(d.mean()),public_lengths=transfer(d,ns,bins),short=float(d[ns<=50].mean()),
                    first_fixed=int(((yy[top[k]]>0)&(yy[top[b]]==0)).sum()),first_lost=int(((yy[top[k]]==0)&(yy[top[b]]>0)).sum()))
            res[wave]=dict(feeds=len(ns),baseline=float(nd['base'].mean()),versus_base={k:cmp(k,'base') for k in extra},real_vs_control=cmp('real_residual','control_residual'))
        ndcgs[stage]=res
    out=dict(training_cutoff=half,proxy_train_buyers=int(np.unique(f[first]).size),proxy_training_candidates=int(m.sum()),
             future_witness_labels=int(target[m].sum()),calibration_feeds=int(np.unique(f[second]).size),
             temporal_transfer=wproxy,weights=weights,ndcg=ndcgs)
    (HERE/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(wproxy);print([(k,w,{r:round(z['delta'],6) for r,z in info['versus_base'].items()}) for k,rows in ndcgs.items() for w,info in rows.items()])
if __name__=='__main__':main()

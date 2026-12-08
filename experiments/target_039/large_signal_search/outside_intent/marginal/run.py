import json
from pathlib import Path
import numpy as np
import polars as pl
import lightgbm as lgb
from scipy.special import expit,logit
from ..data import HERE as PREV,WORK as PARENT,CUT,VAL,VFILES,Q
from ..hindsight import candidate_frame
from ..model import HIST,COUNT,QUALITY
from ...choice_expert.evaluate import components,calibration,ranked_metrics,official_scorer,FIT_END,TUNE_END,BINS,transfer
from ...organic_choices.evaluate import baselines
from ...shared_assortment.evaluate import both_wrong

HERE=Path(__file__).resolve().parent
WORK=PARENT/'marginal'
GROUP=HIST+COUNT+QUALITY
FEATURES=HIST+COUNT+[*Q,*['p_'+k for k in Q]]+['prob']
ARMS=['direct','future','sham']


def model(x,y,w,rounds,leaves):
    return lgb.train(dict(objective='binary',num_leaves=leaves,learning_rate=.078,max_bin=90,min_data_in_leaf=160,
                          lambda_l2=9,num_threads=4,verbosity=-1,force_col_wise=True,seed=91368),
                     lgb.Dataset(x,y,weight=w/w.mean(),categorical_feature=[0,1]),num_boost_round=rounds)


def distribution(frame):
    frame=frame.sort('feed_id','node')
    score=frame['logit'].to_numpy().astype(float);st,sz=components(frame['feed_id'].to_numpy())
    e=np.exp(score-np.repeat(np.maximum.reduceat(score,st),sz));p=e/np.repeat(np.add.reduceat(e,st),sz)
    np.testing.assert_allclose(np.add.reduceat(p,st),1.,atol=1e-8,rtol=0)
    # Single random topic per buyer. Draws only use that slate's pre-show model probabilities.
    rng=np.random.default_rng(781622);sham=np.zeros(len(frame),bool)
    for i,n in zip(st,sz):
        j=rng.choice(n,p=p[i:i+n]);sham[i+j]=True
    return frame.with_columns(pl.Series('prob',p),pl.Series('sham',sham))


def groups():
    source=pl.read_parquet(PARENT/'source.parquet').sort('feed_id','node')
    v=pl.read_parquet(PARENT/'val.parquet').sort('feed_id','node')
    fold=source['user_id'].hash(33102).to_numpy()%2;train=source['timestamp'].to_numpy()<CUT
    x=source.select(GROUP).to_numpy().astype('f4');label=source['future'].to_numpy().astype('f4')
    w=1./source['choices'].to_numpy()
    z=np.zeros(len(source));valid=np.zeros(len(v));vx=v.select(GROUP).to_numpy().astype('f4')
    for f in [0,1]:
        use=train&(fold!=f);test=train&(fold==f);m=model(x[use],label[use],w[use],100,24)
        z[test]=m.predict(x[test],raw_score=True,num_threads=4)
        z[~train]+=.5*m.predict(x[~train],raw_score=True,num_threads=4)
        valid+=.5*m.predict(vx,raw_score=True,num_threads=4)
    return distribution(source.with_columns(pl.Series('logit',z))),distribution(v.with_columns(pl.Series('logit',valid)))


def items():
    sg,vg=groups()
    pack=[]
    for name,g in [('train',sg),('val',vg)]:
        meta=g.select('feed_id','timestamp').unique()
        raw=candidate_frame(meta) if name=='train' else candidate_frame(meta,VAL,VFILES)
        use=['feed_id','node',*HIST,*COUNT,'prob']+(['sham','future'] if name=='train' else [])
        out=(raw.join(g.select(use),on=['feed_id','node'],how='left',validate='m:1').with_columns(pl.col('prob').fill_null(0))
             .join(meta,on='feed_id',validate='m:1').sort('feed_id','item_id'))
        if name=='train':
            out=out.with_columns(pl.col('sham','future').fill_null(False))
        out.write_parquet(WORK/(name+'.parquet'))
        print('item features',name,len(out),flush=True)


def predict(m,x,flag=None):
    if flag is None:return m.predict(x,num_threads=4)
    return m.predict(np.column_stack([x,flag]).astype('f4'),num_threads=4)


def main():
    WORK.mkdir(exist_ok=True)
    if not (WORK/'val.parquet').exists():items()
    s=pl.read_parquet(WORK/'train.parquet');v=pl.read_parquet(WORK/'val.parquet')
    x=s.select(FEATURES).to_numpy().astype('f4');vx=v.select(FEATURES).to_numpy().astype('f4')
    y=s['target'].to_numpy().astype('f4');w=1./s.select(pl.len().over('feed_id')).to_series().to_numpy();fit=s['timestamp'].to_numpy()<CUT
    ph=s['prob'].to_numpy()[~fit];pv=v['prob'].to_numpy()
    preds={};source_preds={}
    for arm in ARMS:
        actual=arm!='direct'
        xx=x[fit] if not actual else np.column_stack([x[fit],s[arm].to_numpy()[fit]]).astype('f4')
        m=model(xx,y[fit],w[fit],105,30);m.save_model(WORK/(arm+'.txt'))
        del xx
        for name,p,z,out in [('held',ph,x[~fit],source_preds),('official',pv,vx,preds)]:
            if actual:
                a=predict(m,z,np.zeros(len(z),'f4'));b=predict(m,z,np.ones(len(z),'f4'))
                out[arm]=logit(np.clip(a+p*(b-a),1e-9,1-1e-9))
                if name=='held':
                    flag=s[arm].to_numpy()[~fit]
                    out[arm+'_observed']=logit(np.clip(np.where(flag,b,a),1e-9,1-1e-9))
            else:out[arm]=logit(np.clip(predict(m,z),1e-9,1-1e-9))
        print('ranker',arm,flush=True)
    raw,old,_,bas,receipt=baselines()
    assert v.select('feed_id','item_id','target').cast(raw.select('feed_id','item_id','target').schema).equals(raw.select('feed_id','item_id','target'))
    f,i,t,lab=[raw[k].to_numpy() for k in ('feed_id','item_id','timestamp','target')]
    st,sz=components(f);sc={'base':bas['choice_release']};weights={}
    for key,a in [('future_vs_direct',preds['future']-preds['direct']),('sham_vs_direct',preds['sham']-preds['direct']),
                  ('full_future',preds['future']),('full_direct',preds['direct']),('full_sham',preds['sham'])]:
        sc[key],weights[key]=calibration(sc['base'].astype(float),a,lab,f,old,st,sz)
    judge=official_scorer();bins=json.loads(BINS.read_text())['bins'];res={}
    for name,sel in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,yy,ii=f[sel],lab[sel],i[sel];sts,nn=components(ff);n={};tp={}
        for k,z in sc.items():
            n[k],tp[k]=ranked_metrics(z[sel],ff,ii,yy)
            np.testing.assert_allclose(n[k].mean(),judge(pl.DataFrame(dict(feed_id=ff,target=yy,score=z[sel])))['ndcg'],rtol=0,atol=1e-12)
        np.testing.assert_allclose(n['base'].mean(),receipt['waves'][name]['metrics']['add_personal_vs_intrinsic']['ndcg'],atol=1e-12,rtol=0)
        def contrast(a,b):
            z=n[a]-n[b];return dict(ndcg=n[a].mean(),delta=z.mean(),public_mix=transfer(z,nn,bins),
                       first_fixed=int(((yy[tp[a]]>0)&(yy[tp[b]]==0)).sum()),first_lost=int(((yy[tp[b]]>0)&(yy[tp[a]]==0)).sum()))
        res[name]={k:contrast(k,'base') for k in sc if k!='base'}
        res[name]['true_vs_sham_residual']=contrast('future_vs_direct','sham_vs_direct')
    source={}
    for name,z in source_preds.items():
        n,_=ranked_metrics(z,s['feed_id'].to_numpy()[~fit],s['item_id'].to_numpy()[~fit],y[~fit])
        source[name]=float(n.mean())
    hard=both_wrong(raw,sc['base'],{k:sc[k] for k in ['future_vs_direct','sham_vs_direct']})
    out=dict(training_rows=int(fit.sum()),held_source_rows=int((~fit).sum()),source_ndcg=source,weights=weights,waves=res,difficult_topics=hard)
    (HERE/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(source,{n:v['future_vs_direct'] for n,v in res.items()},flush=True)

if __name__=='__main__':main()

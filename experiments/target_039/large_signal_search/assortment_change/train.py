"""Conditional choice of the current positive's theme using an own or matched previous offered slate."""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from .data import WORK,HERE
from ..organic_choices.data import CUT
from experiments.neural_fulltrain_20261117.compare import digest

CUR=['category','sid','log_n','share','cat_share','within_cat','size','cat_size','n_topics','rank','range','hhi',
     'category_rank','market_rank','active_vs_average']
PAST=['log_previous_n','previous_share','previous_category_share','previous_within_category','previous_size','previous_topics',
      'new_topic','new_category','delta_share','delta_within_category','delta_category','log_ratio','within_log_ratio',
      'cat_log_ratio','supply_surprise','previous_overlap','lag','density_change','topic_in_old_per_cat',
      'disappeared_mass','disappeared_mass_in_cat','new_mass','new_mass_in_cat','competitor_transfer']


def features(frame,which=None):
    q=frame
    if which is None:
        q=(q.with_columns(pl.col('current_n').log1p().alias('log_n'),
             (pl.col('current_n')/pl.col('current_total').clip(1)).alias('share'),
             (pl.col('current_cat_n')/pl.col('current_total').clip(1)).alias('cat_share'),
             (pl.col('current_n')/pl.col('current_cat_n').clip(1)).alias('within_cat'),
             pl.col('current_total').log1p().alias('size'),pl.col('current_cat_n').log1p().alias('cat_size'),
             pl.col('current_topics').log1p().alias('n_topics'),
             (pl.col('current_n').rank('average',descending=True).over('feed_id')/pl.len().over('feed_id')).alias('rank'),
             (pl.col('current_n')/pl.col('current_n').max().over('feed_id')).alias('range'),
             (pl.col('current_n').rank('average',descending=True).over('feed_id','category')/pl.len().over('feed_id','category')).alias('category_rank'))
          .with_columns((pl.col('share')**2).sum().over('feed_id').alias('hhi'),
             (pl.col('current_cat_n')/pl.col('current_cat_n').max().over('feed_id')).alias('market_rank'),
             (pl.col('share')*pl.col('current_topics')).log1p().alias('active_vs_average')))
        return q
    tag='prior' if which=='own' else 'donor'
    n,tot,cat,nt=[pl.col(tag+'_'+k).cast(pl.Float64) for k in ('n','total','cat_n','topics')]
    age=(pl.col('timestamp').cast(pl.Int64)-pl.col(tag+'_timestamp')).cast(pl.Float64)
    expcount=(pl.col('current_cat_n')*(n+.5)/(cat+1.))
    q=(q.with_columns(n.log1p().alias('log_previous_n'),(n/tot.clip(1)).alias('previous_share'),
           (cat/tot.clip(1)).alias('previous_category_share'),(n/cat.clip(1)).alias('previous_within_category'),
           tot.log1p().alias('previous_size'),nt.log1p().alias('previous_topics'),
           (n==0).alias('new_topic'),(cat==0).alias('new_category'),
           ((pl.col('current_n')+.5)/(pl.col('current_total')+1.)/((n+.5)/(tot+1.))).log().alias('log_ratio'),
           ((pl.col('current_n')+.5)/(pl.col('current_cat_n')+1.)/((n+.5)/(cat+1.))).log().alias('within_log_ratio'),
           ((pl.col('current_cat_n')+.5)/(pl.col('current_total')+1.)/((cat+.5)/(tot+1.))).log().alias('cat_log_ratio'),
           ((pl.col('current_n')-expcount)/(expcount+1).sqrt()).alias('supply_surprise'),
           (pl.col(('own' if which=='own' else 'donor')+'_overlap')/pl.min_horizontal(nt,pl.col('current_topics')).clip(1)).alias('previous_overlap'),
           (age/3600).log1p().alias('lag'),(pl.col('current_topics')/pl.col('current_total')-nt/tot.clip(1)).alias('density_change'),
           ((n+.5)/(cat+1.)).alias('topic_in_old_per_cat'))
       .with_columns((pl.col('share')-pl.col('previous_share')).alias('delta_share'),
            (pl.col('within_cat')-pl.col('previous_within_category')).alias('delta_within_category'),
            (pl.col('cat_share')-pl.col('previous_category_share')).alias('delta_category'),
            ((tot-n.sum().over('feed_id'))/tot.clip(1)).clip(0,1).alias('disappeared_mass'),
            ((cat-n.sum().over('feed_id','category'))/cat.clip(1)).clip(0,1).alias('disappeared_mass_in_cat'),
            (pl.when(n==0).then(pl.col('current_n')).otherwise(0).sum().over('feed_id')/pl.col('current_total').clip(1)).alias('new_mass'),
            (pl.when(n==0).then(pl.col('current_n')).otherwise(0).sum().over('feed_id','category')/pl.col('current_cat_n').clip(1)).alias('new_mass_in_cat'))
       .with_columns((pl.col('disappeared_mass_in_cat')*pl.col('delta_within_category')).alias('competitor_transfer')))
    return q


def segments(frame):
    f=frame['feed_id'].to_numpy();ss=np.r_[0,1+np.flatnonzero(f[1:]!=f[:-1])]
    return ss,np.diff(np.r_[ss,len(f)])


def prob(z,st,sz):
    v=np.exp(z-np.repeat(np.maximum.reduceat(z,st),sz));return v/np.repeat(np.add.reduceat(v,st),sz)


def choice_model(frame,which,offset,rounds):
    names=CUR if which is None else CUR+PAST
    xx=frame.select(names).to_numpy().astype('f4')
    if not np.isfinite(xx).all():raise ValueError('Nonfinite conditional-choice features')
    y=frame['y'].to_numpy().astype(float);st,sz=segments(frame)
    target=y/np.repeat(np.add.reduceat(y,st),sz);assert np.isfinite(target).all()
    def objective(values,_):
        pp=prob(values+offset,st,sz)
        return pp-target,np.maximum(pp*(1-pp),1e-6)
    pars={'objective':objective,'num_leaves':24 if which is None else 16,'learning_rate':.07,
          'max_bin':80,'num_threads':4,'min_data_in_leaf':260,'lambda_l2':5,'force_col_wise':True,'verbosity':-1,
          'seed':20261120,'deterministic':True,'metric':'None'}
    return lgb.train(pars,lgb.Dataset(xx,label=target,categorical_feature=[0,1],free_raw_data=True),num_boost_round=rounds)


def prediction(model,df,which):
    cols=CUR if which is None else CUR+PAST
    return model.predict(df.select(cols).to_numpy().astype('f4'),raw_score=True,num_threads=4)


def diagnostic(df,models,output):
    st,sz=segments(df);y=df['y'].to_numpy().astype(float)
    yy=y/np.repeat(np.add.reduceat(y,st),sz)
    stats={};hits={}
    for k,v in models.items():
        s=v+np.log(df['exposure'].to_numpy().clip(1e-8))
        p=prob(s,st,sz)
        # rank full topic list by calibrated mass; deterministic topic tie-break is independent of labels.
        f=df['feed_id'].to_numpy();g=df['node'].to_numpy()
        order=np.lexsort((g,-s,f));top=order[st];hit=y[top]>0;hits[k]=hit
        stats[k]={'choice_loss':float(-np.sum(yy*np.log(p.clip(1e-12)))/len(st)),'top_topic_positive_rate':float(hit.mean())}
    bad=(~hits['current'])&(~hits['donor'])
    stats['both_current_and_donor_wrong']={'feeds':int(bad.sum()),'fixed_by_own':int((bad&hits['own']).sum())}
    p=prob(models['current']+np.log(df['exposure'].to_numpy().clip(1e-8)),st,sz)
    actual=features(df,'own')['within_log_ratio'].to_numpy(); donor=features(df,'donor')['within_log_ratio'].to_numpy()
    def imbalance(name,v):
        result=[]
        for lo,hi in zip((-np.inf,-1.,-.3,.3,1.),(-1.,-.3,.3,1.,np.inf)):
            q=(v>=lo)&(v<hi)
            result.append({'bin':[str(lo),str(hi)],'topics':int(q.sum()),'observed_mass':float(yy[q].sum()/len(st)),
                         'expected_current_only_mass':float(p[q].sum()/len(st))})
        stats[name]=result
    imbalance('own_minus_donor_relative_supply',actual-donor)
    return stats


def distribution(df):
    per=(df.group_by('feed_id').agg(
        ((pl.first('timestamp').cast(pl.Int64)-pl.first('prior_timestamp'))/3600.).alias('age_hours'),
        pl.first('current_total','prior_total','current_topics','prior_topics'),
        (pl.col('current_n').filter(pl.col('prior_n')==0).sum()/pl.col('current_n').sum()).alias('new_topic_candidate_share'),
        (pl.col('current_n').filter(pl.col('donor_n')==0).sum()/pl.col('current_n').sum()).alias('donor_new_topic_candidate_share'),
        (pl.col('donor_match').first()==2).cast(pl.Float32).alias('exact_dominant_topic_donor')))
    return {k:{'median':float(per[k].median()),'mean':float(per[k].mean())} for k in per.columns if k!='feed_id'}


def main():
    source=pl.read_parquet(WORK/'source.parquet')
    source=(source.filter(pl.col('current_n')>0).filter((pl.col('y').sum().over('feed_id')>0)&(pl.len().over('feed_id')>1))
       .sort('feed_id','node'))
    src=features(source)
    assert src.select((pl.col('prior_timestamp')<pl.col('timestamp')).all()).item() and src.select((pl.col('donor_timestamp')<pl.col('timestamp')).all()).item()
    fit=src.filter(pl.col('timestamp')<CUT);hold=src.filter(pl.col('timestamp')>=CUT)
    assert not np.intersect1d(fit['user_id'].to_numpy(),hold['user_id'].to_numpy()).size
    val=features(pl.read_parquet(WORK/'val.parquet').filter(pl.col('current_n')>0).sort('feed_id','node'))
    assert not np.intersect1d(source['user_id'].to_numpy(),val['user_id'].to_numpy()).size
    exposure=np.log(fit['exposure'].to_numpy().clip(1e-8));base=choice_model(fit,None,exposure,105)
    fitbase=prediction(base,fit,None)
    base.save_model(WORK/'current.txt')
    hnow=prediction(base,hold,None);vnow=prediction(base,val,None)
    hs={'current':hnow};vs={'current':vnow}
    for k in ('own','donor'):
        xx=features(fit,k);m=choice_model(xx,k,exposure+fitbase,80);del xx
        m.save_model(WORK/(k+'.txt'))
        for d,now,store in ((hold,hnow,hs),(val,vnow,vs)):
            z=prediction(m,features(d,k),k);store[k]=now+z
            alt='donor' if k=='own' else 'own'
            store[k+'_swapped']=now+prediction(m,features(d,alt),k)
    print('fitted heads',len(fit),len(hold),flush=True)
    frame=val.select('feed_id','node').with_columns(*[pl.Series(k,z) for k,z in vs.items()])
    frame.write_parquet(WORK/'predictions.parquet')
    stats={'fit_feeds':fit['feed_id'].n_unique(),'held_feeds':hold['feed_id'].n_unique(),'fit_topics':len(fit),'held_topics':len(hold),
        'paired_val_feeds':val['feed_id'].n_unique(),'no_official_buyers_in_source':True,'source_sha256':digest(WORK/'source.parquet'),
        'lag_limit_seconds':int(fit.select('feed_id','timestamp','prior_timestamp').unique('feed_id').select((pl.col('timestamp')-pl.col('prior_timestamp')).quantile(.95)).item()),
        'diagnostics':diagnostic(hold,hs,WORK),'distributions':{k:distribution(z) for k,z in (('production_held',hold),('official_val_with_prior',val))}}
    (HERE/'training.json').write_text(json.dumps(stats,indent=2)+'\n')
    print({k:v for k,v in stats['diagnostics'].items() if k in ('current','own','donor','both_current_and_donor_wrong')},flush=True)


if __name__=='__main__':main()

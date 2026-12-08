import json
import numpy as np
import lightgbm as lgb
import polars as pl
from scipy.special import expit
from .data import WORK,HERE,CUT,Q
from ..shared_assortment.evaluate import both_wrong
from ..choice_expert.evaluate import components,calibration,ranked_metrics,official_scorer,FIT_END,TUNE_END,BINS,transfer
from ..organic_choices.evaluate import baselines

HIST=['category','sid','history_count','nh','depth','rec4','rec16','rec48','src1','type1']
COUNT=['offered','size','cn','share','catshare','choices']
QUALITY=[k+stat for k in [*Q,*['p'+q for q in Q]] for stat in ['_mean','_max']]
ARMS={'hist':(HIST,'future'),'count':(HIST+COUNT,'future'),'real':(HIST+COUNT+QUALITY,'future'),
      'rotate':(HIST+COUNT+[k+'_s' for k in QUALITY],'future'),'current':(HIST+COUNT+QUALITY,'current')}


def held_metrics(frame,logit):
    group=frame['feed_id'].to_numpy();st,sz=components(group);y=frame['future'].to_numpy().astype(float)
    assert (np.add.reduceat(y,st)==1).all()
    raw=np.exp(logit-np.repeat(np.maximum.reduceat(logit,st),sz));p=raw/np.repeat(np.add.reduceat(raw,st),sz)
    # Within one feed ties each receive an equal allocation for the top-one diagnostic.
    top=logit==np.repeat(np.maximum.reduceat(logit,st),sz);hit=np.add.reduceat(top*y,st)/np.add.reduceat(top,st)
    return dict(choice_accuracy=float(hit.mean()),choice_nll=float(-np.sum(y*np.log(p))/len(st)))


def main():
    d=pl.read_parquet(WORK/'source.parquet').sort('feed_id','node')
    v=pl.read_parquet(WORK/'val.parquet')
    fit=d['timestamp'].to_numpy()<CUT;held=d.filter(~pl.Series(fit))
    assert d['feed_id'].n_unique()==d['user_id'].n_unique() and not np.intersect1d(held['user_id'].to_numpy(),d.filter(pl.Series(fit))['user_id'].to_numpy()).size
    bank=v.select('feed_id','node');summaries={};w=1./d['choices'].to_numpy()
    for k,(features,target) in ARMS.items():
        X=d.select(features).to_numpy().astype('f4')
        model=lgb.train(dict(objective='binary',num_leaves=28,learning_rate=.065,lambda_l2=8,max_bin=128,
                             min_data_in_leaf=100,seed=26747,num_threads=4,force_col_wise=True,verbosity=-1),
            lgb.Dataset(X[fit],d[target].to_numpy().astype('f4')[fit],weight=w[fit]/w[fit].mean(),categorical_feature=[0,1]),
            num_boost_round=140)
        out=model.predict(X[~fit],raw_score=True,num_threads=4)
        summaries[k]=held_metrics(held,out);model.save_model(WORK/(k+'.txt'))
        bank=bank.with_columns(pl.Series(k,model.predict(v.select(features).to_numpy().astype('f4'),raw_score=True,num_threads=4)))
        print('held topic',k,summaries[k],flush=True)
    c=pl.read_parquet(WORK/'candidates.parquet').join(bank,on=['feed_id','node'],validate='m:1',how='left').sort('feed_id','item_id')
    c.write_parquet(WORK/'predictions.parquet')
    raw,eligible,_,bas,receipt=baselines()
    f,i,t,y=[raw[k].to_numpy() for k in ('feed_id','item_id','timestamp','target')]
    assert c.select('feed_id','item_id').cast(raw.select('feed_id','item_id').schema).equals(raw.select('feed_id','item_id'))
    st,sz=components(f)
    ok=c['real'].is_not_null().to_numpy()
    r={k:c[k].fill_null(0).to_numpy() for k in ARMS}
    signals={k+'_minus_history':z-r['hist'] for k,z in r.items() if k!='hist'}
    signals['real_minus_rotate']=r['real']-r['rotate'];signals['real_minus_count']=r['real']-r['count']
    scores={'base':bas['choice_release']};weights={}
    for k,signal in signals.items():
        scores[k],weights[k]=calibration(scores['base'].astype(float),signal,y,f,eligible,st,sz)
    judge=official_scorer();bins=json.loads(BINS.read_text())['bins'];waves={}
    for wave,mask in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        yy,ff,ii=y[mask],f[mask],i[mask];sts,szs=components(ff)
        metrics={};tops={}
        for k,z in scores.items():
            metrics[k],tops[k]=ranked_metrics(z[mask],ff,ii,yy)
            np.testing.assert_allclose(metrics[k].mean(),judge(pl.DataFrame(dict(feed_id=ff,target=yy,score=z[mask])))['ndcg'],rtol=0,atol=1e-12)
        np.testing.assert_allclose(metrics['base'].mean(),receipt['waves'][wave]['metrics']['add_personal_vs_intrinsic']['ndcg'],rtol=0,atol=1e-12)
        def delta(a,b):
            z=metrics[a]-metrics[b]
            return dict(ndcg=metrics[a].mean(),delta=z.mean(),public_mix=transfer(z,szs,bins),improved=int((z>1e-12).sum()),worsened=int((z< -1e-12).sum()),
                        fixed=int(((yy[tops[a]]>0)&(yy[tops[b]]==0)).sum()),lost=int(((yy[tops[b]]>0)&(yy[tops[a]]==0)).sum()))
        dlt={k:delta(k,'base') for k in scores if k!='base'}
        dlt.update({f'real_vs_{j}':delta('real_minus_history',j+'_minus_history') for j in ('rotate','count','current')})
        waves[wave]=dict(covered_candidates=int(ok[mask].sum()),coverage=float(ok[mask].mean()),contrasts=dlt)
    hard=both_wrong(raw,scores['base'],{k:scores[k] for k in ('real_minus_history','current_minus_history','rotate_minus_history')})
    out=dict(fit_buyers=d.filter(pl.Series(fit))['user_id'].n_unique(),held_buyers=held['user_id'].n_unique(),fit_groups=int(fit.sum()),held_groups=len(held),
             held_scores=summaries,weights=weights,waves=waves,difficult_topics=hard)
    (HERE/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print({w:v['contrasts']['real_minus_history'] for w,v in waves.items()},flush=True)

if __name__=='__main__':main()

"""Measure the information in a subsequent unrelated listing versus its forecast before display."""
import json
import numpy as np
import polars as pl
import lightgbm as lgb
from .data import WORK,HERE,Codebook,TRAIN,FIELDS,FILES,Q,CUT
from .model import HIST,COUNT,QUALITY
from ..choice_expert.evaluate import components,calibration,ranked_metrics,official_scorer

def candidate_frame(meta, root=TRAIN, files=FILES):
    ids=meta['feed_id'];out=[];book=Codebook(root)
    cols=['item_id','item_id__embedding_idx','category_id','target',*FIELDS]
    for file in files:
        df=pl.scan_parquet(file).select('feed_id','user_embedding',*cols).filter(pl.col('feed_id').is_in(ids.implode())).collect()
        if not len(df):continue
        flat=df.select('feed_id',*cols).explode(cols)
        user=df['user_embedding'].explode().to_numpy().reshape(-1,128).astype('f4')
        user/=np.maximum(np.linalg.norm(user,axis=1,keepdims=True),1e-7)
        ix=flat['item_id__embedding_idx'].to_numpy();u=np.repeat(user,df['item_id'].list.len().to_numpy(),axis=0)
        v=book.vec[ix.clip(0)].astype('f4')
        sim=np.sum(v*u,axis=1)/np.maximum(np.linalg.norm(v,axis=1),1e-7)*(ix>=0)
        o=flat.with_columns(pl.Series('node',book.nodes(ix,flat['category_id'])),pl.Series('cos',sim))
        out.append(o.drop('item_id__embedding_idx','category_id').with_columns(*[(pl.col(k).rank('average').over('feed_id')/pl.len().over('feed_id'))
                     .cast(pl.Float32).alias('p_'+k) for k in Q]))
    return pl.concat(out)

def train_model(x,y,w,cats,leaf=22):
    return lgb.train(dict(objective='binary',num_leaves=leaf,learning_rate=.075,lambda_l2=8,max_bin=90,
                          min_data_in_leaf=110,seed=39961,num_threads=4,verbosity=-1,force_col_wise=True),
                     lgb.Dataset(x,y,weight=w/w.mean(),categorical_feature=cats),num_boost_round=105)


def main():
    table=pl.read_parquet(WORK/'source.parquet').sort('feed_id','node')
    m=table.select('feed_id','user_id','timestamp').unique().sort('timestamp','feed_id')
    fit=m.filter(pl.col('timestamp')<CUT)
    boundary=fit['timestamp'][len(fit)//2]
    def sample(q,n):
        return q.sort(pl.col('user_id').hash(seed=3272)).head(n)
    fit1=sample(fit.filter(pl.col('timestamp')<boundary),24000)
    cal=sample(fit.filter(pl.col('timestamp')>=boundary),16000)
    held=m.filter(pl.col('timestamp')>=CUT)
    meta=pl.concat([v.with_columns(pl.lit(name).alias('split')) for name,v in [('fit',fit1),('cal',cal),('held',held)]])
    for a,b in [(fit1,cal),(fit1,held),(cal,held)]:assert a['timestamp'].max()<b['timestamp'].min() and not np.intersect1d(a['user_id'],b['user_id']).size
    groups=table.join(meta.select('feed_id','split'),on='feed_id',validate='m:1')
    feat=HIST+COUNT+QUALITY
    fit=groups['split'].to_numpy()=='fit'
    x=groups.select(feat).to_numpy().astype('f4')
    theme=train_model(x[fit],groups['future'].to_numpy()[fit].astype('f4'),1./groups['choices'].to_numpy()[fit],[0,1],24)
    score=theme.predict(x,raw_score=True,num_threads=4)
    groups=groups.with_columns(pl.Series('forecast',score))
    compare=groups.filter(pl.col('split')!='fit').sort('feed_id','node')
    forecast=[];placebo=[];event=[];strict=[];ids=[];truth_now=[];sham_now=[];pred_now=[]
    for z in compare.partition_by('feed_id',maintain_order=True):
        node=z['node'].to_numpy();s=z['forecast'].to_numpy();n=z['offered'].to_numpy();y=z['current'].to_numpy()
        k=np.where(z['future'].to_numpy())[0].item()
        competitor=np.flatnonzero((node//64==node[k]//64)&(node!=node[k]));strict.append(bool(len(competitor)))
        if not len(competitor):competitor=np.flatnonzero(node!=node[k])
        dist=np.abs(s[competitor]-s[k])+.25*np.abs(np.log(n[competitor]/n[k]))
        j=competitor[np.lexsort((node[competitor],dist))[0]];winner=s.argmax()
        forecast.append(node[winner]);placebo.append(node[j]);event.append(node[k]);ids.append(z['feed_id'][0])
        truth_now.append(y[k]);sham_now.append(y[j]);pred_now.append(y[winner])
    roster=pl.DataFrame({'feed_id':pl.Series(ids,dtype=pl.Int32),'subsequent':event,'matched':placebo,'forecasted':forecast,'same_cat':strict,
                         'actual_chosen':truth_now,'sham_chosen':sham_now,'forecast_chosen':pred_now})
    cand=candidate_frame(meta).join(groups.select('feed_id','node',*HIST,*COUNT),on=['feed_id','node'],validate='m:1',how='left')
    cand=(cand.join(meta.select('feed_id','split'),on='feed_id',validate='m:1').join(roster,on='feed_id',how='left',validate='m:1')
          .sort('feed_id','item_id'))
    cfeat=HIST+COUNT+[*Q,*['p_'+k for k in Q]]
    cc=cand.select(cfeat).to_numpy().astype('f4')
    in_fit=cand['split'].to_numpy()=='fit'
    weights=1./cand.select(pl.len().over('feed_id')).to_series().to_numpy()
    model=train_model(cc[in_fit],cand['target'].to_numpy().astype('f4')[in_fit],weights[in_fit],[0,1],30)
    ev=cand.filter(~pl.Series(in_fit));bs=model.predict(cc[~in_fit],raw_score=True,num_threads=4)
    f,item,tar=[ev[k].to_numpy() for k in ['feed_id','item_id','target']]
    st,sz=components(f);ca=ev['split'].to_numpy()=='cal';test=~ca
    z={'anchor':bs.astype('f4')};co={}
    for k in ['subsequent','matched','forecasted']:
        tag=(ev['node']==ev[k]).to_numpy().astype(float)
        z[k],co[k]=calibration(bs,tag,tar,f,ca,st,sz)
    # Evaluate official all-candidate NDCG. Duplicated item IDs in production still denote distinct positions.
    judge=official_scorer();out={}
    for subset,mask in [('all',test),('other_topic_same_category',test&ev['same_cat'].to_numpy())]:
        yy,ff,ii=tar[mask],f[mask],item[mask];base,bt=ranked_metrics(z['anchor'][mask],ff,ii,yy)
        row=dict(baseline=float(base.mean()),feeds=len(base))
        for k in ['subsequent','matched','forecasted']:
            nd,top=ranked_metrics(z[k][mask],ff,ii,yy)
            np.testing.assert_allclose(nd.mean(),judge(pl.DataFrame(dict(feed_id=ff,target=yy,score=z[k][mask])))['ndcg'],atol=1e-12,rtol=0)
            change=nd-base
            row[k]=dict(ndcg=nd.mean(),delta=change.mean(),improved=int((change>1e-12).sum()),worsened=int((change< -1e-12).sum()),
                        first_fixed=int(((yy[top]>0)&(yy[bt]==0)).sum()),first_lost=int(((yy[bt]>0)&(yy[top]==0)).sum()))
        seen=roster.filter(pl.col('feed_id').is_in(pl.Series(np.unique(ff)).implode()))
        row['topic_contains_current_click']={k:float(seen[k].mean()) for k in ['actual_chosen','sham_chosen','forecast_chosen']}
        out[subset]=row
    res={'fit_buyers':len(fit1),'cal_buyers':len(cal),'held_buyers':len(held),'fit_rows':int(in_fit.sum()),'held_rows':int(test.sum()),
         'cut_time_fit_cal':int(boundary),'cut_time_cal_test':CUT,'calibration':co,'held_production':out}
    (HERE/'hindsight.json').write_text(json.dumps(res,indent=2)+'\n');print(res,flush=True)

if __name__=='__main__':main()

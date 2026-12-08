"""Learn the actual full-feed value of moving a topic's three best original listings."""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from experiments.neural_fulltrain_20261117.compare import digest
from ...choice_expert.evaluate import BINS,FIT_END,TUNE_END,calibration,components,ranked_metrics,transfer
from ...choice_expert.release.second import WORK as CHOICE
from ...organic_choices.evaluate import baselines
from ..evaluate import load,WORK as EP

HERE=Path(__file__).resolve().parent
WORK=EP/'decision'
MODELS=('real','rotate','nohistory')
MARKS=['again','type_change','source_change','kind1','source1','source0','kind2','kind3','kind4']
HIST=['n','history_n','history_topics','last_age','first_age','mean_age','returns','unique_items','run','recent4','recent16','recent48',*['total_'+m for m in MARKS]]
SPECIAL=[p+m for m in MARKS for p in ('last_','run_')]
STRUCT=['category','sid','list_size','topic_size','moved','covered_share','topic_share','category_share','top10_share',
        'list_topics','hhi','top10_hhi','top_gap','score_spread','topic_softmax','top10_best_competitor_share',
        'representative_softmax','outside_best_gap',*[prefix+str(k) for k in (1,2,3) for prefix in ('rank','rank_pct','gap')]]
KEYCOL=['feed_id','node','p1','p2','p3','gain','first_gain']


def build(raw,score,include,covered,groups,signals,history):
    f=raw['feed_id'].to_numpy();i=raw['item_id'].to_numpy();y=raw['target'].to_numpy();st,sz=components(f)
    rows=[];base=np.zeros(len(st));base_top=np.zeros(len(st),dtype=np.int8)
    for j in np.flatnonzero(include):
        start,n=st[j],sz[j];sl=slice(start,start+n);item=i[sl];yy=y[sl];s=score[sl];topic=groups[sl]
        # Representative selection never uses labels. The official ordering for target calculation is separate.
        feature_order=np.lexsort((item,-s));order=np.lexsort((item,yy,-s));evalpos=np.empty(n,'i4');evalpos[order]=np.arange(n)
        discount=1/np.log2(np.arange(n)+2.);ideal=discount[:int(yy.sum())].sum()
        ref=float(yy[order]@discount/ideal) if ideal else 1.;base[j]=ref;base_top[j]=yy[order[0]]
        observed=covered[sl][feature_order];active=topic[feature_order];sorted_score=s[feature_order].astype(float)
        levels,codes,count=np.unique(active,return_inverse=True,return_counts=True)
        t10=np.bincount(codes[:10],minlength=len(count))
        hhi=np.sum((count/n)**2);hhi10=np.sum((t10/min(10,n))**2)
        pi=np.exp(sorted_score-sorted_score[0]);pi/=pi.sum()
        category=active//64
        sizes_by_cat=dict(zip(*np.unique(category,return_counts=True)))
        allx=np.arange(n)
        for k,g in enumerate(levels):
            pos=np.flatnonzero(codes==k)
            if not observed[pos[0]]:continue
            assert observed[pos].all()
            pick=pos[:3];m=len(pick)
            if np.array_equal(pick,np.arange(m)):continue
            idx=feature_order[pick];ev=np.sort(evalpos[idx])
            remaining=np.ones(n,bool);remaining[ev]=False
            moved_order=np.r_[order[ev],order[remaining]]
            nd=float(yy[moved_order]@discount/ideal) if ideal else 1.
            ids=np.full(3,-1,dtype='i8');ids[:m]=item[idx]
            rawfeat=[g//64,g%64,n,count[k],m,observed.mean(),count[k]/n,sizes_by_cat[g//64]/n,
                     t10[k]/min(10,n),len(count),hhi,hhi10,sorted_score[0]-sorted_score[min(1,n-1)],sorted_score.std(),
                     pi[pos].sum(),np.max(t10[levels!=g],initial=0)/min(10,n),pi[pick].sum(),
                     sorted_score[pick[0]]-sorted_score[allx[codes!=k][0]]]
            for d in range(3):
                if d<m:
                    r=pick[d];rawfeat.extend([r+1,(r+1)/n,sorted_score[0]-sorted_score[r]])
                else:rawfeat.extend([np.nan,np.nan,np.nan])
            loc=start+feature_order[pos[0]]
            rows.append((int(f[start]),int(g),int(ids[0]),int(ids[1]),int(ids[2]),nd-ref,
                         int(yy[moved_order[0]])-int(base_top[j]),*rawfeat,signals['base'][loc],signals['real'][loc],signals['rotate'][loc]))
    cols=KEYCOL+STRUCT+['prob_base','prob_real','prob_rotate']
    table=pl.DataFrame(rows,schema=cols,orient='row')
    table=table.join(history,on=['feed_id','node'],how='left',validate='m:1').sort('feed_id','rank1','node')
    assert table['history_n'].null_count()==0 and table.select('feed_id','node').is_duplicated().sum()==0
    return table,base,base_top


def feature_set(name):
    if name=='nohistory':return STRUCT
    return STRUCT+HIST+['prob_base','prob_'+name]+[k+('_rot' if name=='rotate' else '') for k in SPECIAL]


def fit_predict(train,pred,arm):
    features=feature_set(arm);x=train.select(features).to_numpy().astype('f4')
    w=1/train.select(pl.len().over('feed_id')).to_series().to_numpy()
    params={'objective':'regression','metric':'l2','num_leaves':12,'min_data_in_leaf':150,'learning_rate':.05,
            'lambda_l2':6,'max_bin':100,'verbosity':-1,'num_threads':3,'force_col_wise':True,'deterministic':True,'seed':92943}
    model=lgb.train(params,lgb.Dataset(x,train['gain'].to_numpy(),weight=w/w.mean(),categorical_feature=[0,1]),num_boost_round=80)
    return model.predict(pred.select(features).to_numpy().astype('f4'),num_threads=3)


def maxima(d,score):
    # Input table is sorted on baseline rank and stable topic ID; ties keep the earliest representative.
    return (d.select(KEYCOL).with_columns(pl.Series('pred',score),d['rank1'])
            .sort(['feed_id','pred','rank1','node'],descending=[False,True,False,False])
            .unique('feed_id',keep='first',maintain_order=True))


def calibrate(samples):
    x=samples['pred'].to_numpy();z=samples['gain'].to_numpy()
    slope=max(0.,float(np.mean((x-x.mean())*(z-z.mean()))/(np.var(x)+.01**2)))
    intercept=float(z.mean()-slope*x.mean())
    return {'slope':slope,'intercept':intercept,'accept_rule':'slope * predicted winner value + intercept > 0',
            'raw_threshold':float(-intercept/slope) if slope>0 else None,'forward_winners':len(x),'mean_actual_winner_gain':float(z.mean()),
            'mean_predicted_winner_gain':float(x.mean()),'forward_accepted':int((slope*x+intercept>0).sum())}


def main():
    WORK.mkdir(parents=True,exist_ok=True)
    raw,fit,anchor,baseline,receipt=baselines()
    f,t,u,i,y=[raw[c].to_numpy() for c in ('feed_id','timestamp','user_id','item_id','target')];st,sz=components(f);ft,fu,ff=t[st],u[st],f[st]
    valid=fit[st];assert valid.sum()==7533
    covered,groups,signals=load(EP/'ranking.parquet',raw)
    history=pl.read_parquet(EP/'val.parquet',columns=['feed_id','node',*HIST,*SPECIAL,*[k+'_rot' for k in SPECIAL]])
    half=pl.read_parquet(CHOICE/'validation-predictions-equal-42-666.parquet')
    expert=half['direct'].to_numpy().astype(float)-half['intrinsic'].to_numpy().astype(float)
    times=np.sort(ft[valid]);cut1=times[len(times)//2];cut2=times[3*len(times)//4]
    samples={k:[] for k in MODELS};folds=[]
    for j,(lo,hi) in enumerate(((cut1,cut2),(cut2,FIT_END)),1):
        hold=valid&(ft>lo)&(ft<=hi);buyers=np.unique(fu[hold&(fu>0)])
        grow=valid&(ft<=lo)&~((fu>0)&np.isin(fu,buyers));rows=np.repeat(grow,sz)
        assert ft[grow].max()<ft[hold].min() and not np.intersect1d(fu[grow&(fu>0)],buyers).size
        subbase,w=calibration(anchor,expert,y,f,rows,st,sz)
        a,_,_=build(raw,subbase,grow|hold,covered,groups,signals,history)
        tr=a.filter(pl.col('feed_id').is_in(pl.Series(ff[grow]).implode()))
        cv=a.filter(pl.col('feed_id').is_in(pl.Series(ff[hold]).implode()))
        for arm in MODELS:samples[arm].append(maxima(cv,fit_predict(tr,cv,arm)))
        folds.append({'fold':j,'fit_feeds':int(grow.sum()),'calibration_feeds':int(hold.sum()),
             'calibration_eligible_feeds':cv['feed_id'].n_unique(),'max_fit_timestamp':int(ft[grow].max()),
             'min_hold_timestamp':int(ft[hold].min()),'choice_weights':w})
        print('forward',folds[-1],flush=True)
    gates={k:calibrate(pl.concat(v)) for k,v in samples.items()}
    print('frozen gates',gates,flush=True)
    # Refit the predeclared learner on all available OOF feeds; the threshold and model recipe stay frozen.
    strong=baseline['choice_release'];held=ft>FIT_END
    allact,bnd,btop=build(raw,strong,valid|held,covered,groups,signals,history)
    train=allact.filter(pl.col('feed_id').is_in(pl.Series(ff[valid]).implode()))
    hx=allact.filter(pl.col('feed_id').is_in(pl.Series(ff[held]).implode()))
    hx.select(KEYCOL).write_parquet(WORK/'actions-held.parquet')
    acts={};tops={};choices={};fired={}
    for arm in MODELS:
        winner=maxima(hx,fit_predict(train,hx,arm));ind=np.searchsorted(ff,winner['feed_id'].to_numpy())
        assert np.array_equal(ff[ind],winner['feed_id'].to_numpy())
        accept=gates[arm]['slope']*winner['pred'].to_numpy()+gates[arm]['intercept']>0
        for label,apply in ((arm,accept),(arm+'_forced',np.ones(len(ind),bool))):
            delta=np.zeros(len(st));topchange=np.zeros(len(st),'i1');go=np.zeros(len(st),bool);node=np.full(len(st),-1,'i4')
            rows=ind[apply];delta[rows]=winner['gain'].to_numpy()[apply];topchange[rows]=winner['first_gain'].to_numpy()[apply]
            go[rows]=True;node[rows]=winner['node'].to_numpy()[apply]
            acts[label]=delta;tops[label]=btop+topchange;fired[label]=go;choices[label]=node
    oracle=maxima(hx,hx['gain'].to_numpy())
    ind=np.searchsorted(ff,oracle['feed_id'].to_numpy());take=oracle['gain'].to_numpy()>0
    acts['oracle']=np.zeros(len(st));acts['oracle'][ind[take]]=oracle['gain'].to_numpy()[take]
    tops['oracle']=btop.copy();tops['oracle'][ind[take]]+=oracle['first_gain'].to_numpy()[take]
    fired['oracle']=np.zeros(len(st),bool);fired['oracle'][ind[take]]=True
    acts['keep']=np.zeros(len(st));tops['keep']=btop;fired['keep']=np.zeros(len(st),bool)
    bins=json.loads(BINS.read_text())['bins']
    results={'protocol_sha256':digest(HERE/'protocol.md'),'program_sha256':digest(HERE/'run.py'),'rank_input_sha256':digest(EP/'ranking.parquet'),
             'folds':folds,'frozen_gates':gates,'fit':{'all_feeds':int(valid.sum()),'eligible_feeds':train['feed_id'].n_unique(),'actions':len(train)},
             'waves':{}}
    all_eligible=np.isin(ff,hx['feed_id'].unique().to_numpy())
    for wave,sel in (('early',held&(ft<=TUNE_END)),('late',ft>TUNE_END),('pooled',held)):
        rows=np.repeat(sel,sz);native,_=ranked_metrics(strong[rows],f[rows],i[rows],y[rows])
        np.testing.assert_allclose(bnd[sel],native,rtol=0,atol=1e-12)
        assert np.isclose(native.mean(),receipt['waves'][wave]['metrics']['add_personal_vs_intrinsic']['ndcg'],atol=1e-12,rtol=0)
        def comp(a,b):
            d=acts[a][sel]-acts[b][sel];top=tops[a][sel]-tops[b][sel]
            return {'ndcg':float((native+acts[a][sel]).mean()),'delta_full_ndcg':float(d.mean()),'delta_public_weights':transfer(d,sz[sel],bins),
                    'helped':int((d>1e-12).sum()),'hurt':int((d< -1e-12).sum()),'top1_fixed':int((top>0).sum()),'top1_lost':int((top<0).sum()),
                    'actions_taken':int(fired[a][sel].sum())}
        out={a+'_vs_keep':comp(a,'keep') for a in acts if a!='keep'}
        for b in ('nohistory','rotate'):out['real_vs_'+b]=comp('real',b)
        results['waves'][wave]={'total_feeds':int(sel.sum()),'eligible_feeds':int((all_eligible&sel).sum()),
             'source_actions':hx.filter(pl.col('feed_id').is_in(pl.Series(ff[sel]).implode())).height,'comparisons':out}
        print(wave,{name:out[name] for name in ('real_vs_keep','real_vs_rotate','oracle_vs_keep')},flush=True)
    pl.DataFrame({'feed_id':ff[held],**{k:choices[k][held] for k in MODELS}}).write_parquet(WORK/'selected.parquet')
    (HERE/'results.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':main()

"""Conditional and intrinsic preferences on true double exposures and their controls."""
import json
import numpy as np
import polars as pl
from .data import HERE,WORK,paths
from ..preferences import FEATS,VAL_PATH,matrix,fit,evaluate_source
from ...market.graph import RAW_TRAIN,embeddings
from ...organic_choices.evaluate import baselines
from ...choice_expert.evaluate import components,calibration,ranked_metrics,official_scorer,FIT_END,TUNE_END
from features import candidate_features


def source_features():
    dest=WORK/'features';dest.mkdir(exist_ok=True)
    panel=pl.read_parquet(WORK/'panel.parquet')
    roles=pl.concat([panel.select('held','key','flip','feed_id',
        (pl.col('key')//(2**32) if role==0 else pl.col('key')%(2**32)).cast(pl.Int32).alias('item_id'),pl.lit(role).alias('role')) for role in [0,1]])
    keys=roles.select('feed_id','item_id').unique();feeds=keys['feed_id'].unique()
    em=embeddings(RAW_TRAIN)
    for j,path in enumerate(paths()):
        out=dest/f'{j:03d}.parquet'
        if out.exists():continue
        raw=pl.scan_parquet(path).filter(pl.col('feed_id').is_in(feeds.implode())).collect()
        if not len(raw): continue
        tmp=WORK/'feature_batch.parquet';raw.write_parquet(tmp)
        source=candidate_features(tmp,em).select('feed_id','item_id',*FEATS)
        subset=source.join(keys,on=['feed_id','item_id'],how='semi')
        subset.write_parquet(out)
        if (j+1)%64==0: print('Feature shards',j+1,flush=True)
    features=pl.scan_parquet(str(dest/'*.parquet')).collect()
    rows=roles.join(features,on=['feed_id','item_id'],validate='m:1').sort('held','key','flip','role')
    assert len(roles)==len(rows) and set(rows.select('feed_id','item_id').iter_rows())==set(keys.iter_rows())
    rows.write_parquet(WORK/'features.parquet')


def shuffled(y,cat,gap):
    strata=cat.astype(np.int32)*4+np.digitize(gap,[.3,1.])
    rng=np.random.default_rng(74);out=y.copy()
    for g in np.unique(strata):
        take=np.flatnonzero(strata==g);out[take]=y[rng.permutation(take)]
    return out


def estimates():
    p=pl.read_parquet(WORK/'support.parquet').sort('held','key','flip')
    d=pl.read_parquet(WORK/'features.parquet').sort('held','key','flip','role')
    s=p.filter(pl.col('flip')==0);count=len(s)
    assert d.select('held','key','flip','feed_id').unique(maintain_order=True).equals(p.select('held','key','flip','feed_id'))
    m=matrix(d).reshape(count,2,2,-1)
    diff=m[:,:,0]-m[:,:,1]
    win=p['a_won'].to_numpy().reshape(-1,2)
    disc=win[:,0]!=win[:,1]
    y=win[:,0].astype(float)
    lo=np.log(3.+p['top_pos'].to_numpy()).reshape(-1,2)
    hi=np.log(3.+p['bottom_pos'].to_numpy()).reshape(-1,2)
    gap=hi-lo;size=np.log(p['size'].to_numpy()).reshape(-1,2)
    cats=s['category_id'].to_numpy();held=s['held'].to_numpy()
    supported=s['supported'].to_numpy(); vis=s['both_reached'].to_numpy()
    last_action=p['reached'].to_numpy().reshape(-1,2)
    lower=p['bottom_pos'].to_numpy().reshape(-1,2)
    external_witness=(last_action>lower).all(1)
    available={'supported':supported,'both_reached':supported&vis,'verified_reexposure':supported&vis&s['visible_support'].to_numpy(),
               'independent_deeper_action':supported&external_witness}
    results={};wts={}
    for name,gate in available.items():
        for task in ['switch','common_winner']:
            # Different winners isolate interaction by subtracting the same pair's fixed quality.
            # Same winner identifies pair desirability by averaging quality in opposite orders.
            swings=task=='switch';labels=disc if swings else ~disc
            cross=diff[:,0]-diff[:,1] if swings else diff.mean(1)
            pos=(np.column_stack([gap.mean(1),gap.min(1),lo.mean(1),size.mean(1)]) if swings else
                 np.column_stack([gap[:,0]-gap[:,1],lo[:,0]-lo[:,1],size[:,0]-size[:,1]]))
            tr=gate&labels&~held;te=gate&labels&held
            scale=cross[tr].std(0).clip(.01);zz=(pos-pos[tr].mean(0))/pos[tr].std(0).clip(.01)
            z=np.column_stack([np.ones(count),zz]);x=np.column_stack([z,cross/scale])
            ctl=shuffled(y[tr],cats[tr],gap.mean(1)[tr])
            n=fit(z[tr],y[tr]);real=fit(x[tr],y[tr]);null=fit(x[tr],ctl)
            tag=name+'_'+task
            results[tag]={'training_rows':int(tr.sum()),'held_rows':int(te.sum()),'training_users':p.filter(np.repeat(tr,2))['user_id'].n_unique(),
                         'held_users':p.filter(np.repeat(te,2))['user_id'].n_unique(),'training_labels_changed':int((ctl!=y[tr]).sum())}
            for k,v,xx in [('position',n,z),('real',real,x),('shuffled',null,x)]:
                stats=evaluate_source(xx[te],y[te],v);stats['positive_labels']=stats.pop('earlier_won_twice')
                results[tag][k]=stats
                if k!='position':wts[tag+'_'+k]=v[z.shape[1]:]/scale
    (HERE/'source_scores.json').write_text(json.dumps(results,indent=2)+'\n')
    print('Direct strict supervision',results['supported_switch'],flush=True)
    return wts


def evaluate():
    coef=estimates()
    raw,fitmask,_,bases,receipt=baselines()
    ff,ii,yy,tt=[raw[k].to_numpy() for k in ['feed_id','item_id','target','timestamp']]
    st,sz=components(ff)
    rows=pl.read_parquet(VAL_PATH,columns=['feed_id','item_id','target',*FEATS]).sort('feed_id','item_id')
    for k in ['feed_id','item_id','target']:np.testing.assert_array_equal(rows[k],raw[k])
    xx=matrix(rows)
    scores={'release':bases['choice_release']};weights={}
    for name,c in coef.items():
        pred=xx@c
        scores[name],weights[name]=calibration(scores['release'].astype(float),pred,yy,ff,fitmask,st,sz)
    judge=official_scorer()
    out={'calibration_feeds':int(np.unique(ff[fitmask]).size),'calibration_weights':weights,'waves':{}}
    for name,mask in [('early',(tt>FIT_END)&(tt<=TUNE_END)),('late',tt>TUNE_END)]:
        f,i,y=ff[mask],ii[mask],yy[mask]
        nd={};tops={};vals={};pairs={}
        frame=pl.DataFrame({'feed_id':f,'target':y})
        for k,v in scores.items():
            score=v[mask].astype(np.float32); nd[k],tops[k]=ranked_metrics(score,f,i,y)
            audit=judge(frame.with_columns(pl.Series('score',score)))
            np.testing.assert_allclose(audit['ndcg'],nd[k].mean(),atol=1e-12,rtol=0)
            vals[k]={'NDCG':float(nd[k].mean()),'first_positive':int(y[tops[k]].sum())}
        arch=receipt['waves'][name]['metrics']['add_personal_vs_intrinsic']
        np.testing.assert_allclose(vals['release']['NDCG'],arch['ndcg'],rtol=0,atol=1e-12)
        assert vals['release']['first_positive']==arch['top1_positives']
        for k in coef:
            if not k.endswith('_real'):continue
            for other in ['release',k.rsplit('_',1)[0]+'_shuffled']:
                v=nd[k]-nd[other];a=y[tops[k]];b=y[tops[other]]
                pairs[k+'_minus_'+other]={'delta':float(v.mean()),'better':int((v>1e-12).sum()),'worse':int((v< -1e-12).sum()),
                        'first_fixed':int(((a==1)&(b==0)).sum()),'first_spoiled':int(((a==0)&(b==1)).sum())}
        out['waves'][name]={'metrics':vals,'contrasts':pairs}
        print(name,'strict',pairs['supported_switch_real_minus_release'],flush=True)
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    source_features()
    evaluate()

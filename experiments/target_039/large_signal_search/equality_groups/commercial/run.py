"""Estimate observed/expected commercial demand of other buyers and carry just that statistic to new slates."""
import json
from pathlib import Path
import lightgbm as lgb
import numpy as np
import polars as pl

from .data import HERE,WORK,NUISANCE_END,DEMAND_END,RAW
from ..rank import logits
from ...personal_matrix.evaluate import BASE,prepare
from experiments.neural_fulltrain_20261117.compare import ordinal,per_feed_ndcg
from experiments.target_039.learner.fit import FIT_END,TUNE_END
from experiments.target_039.position_permutation.refit.evaluate import official_scorer


def nuisance_fields(d):
    p=d['pos'].to_numpy().astype(np.float32)
    last=d['last'].to_numpy().astype(np.float32)
    n=d['size'].to_numpy().astype(np.float32)
    return np.column_stack((d.select('category_id','sem',*RAW,'bucket').to_numpy(),n,p,last-p,p/n.clip(1),np.log1p(p))).astype(np.float32)


def nuisance(d):
    stage=d.filter(pl.col('timestamp')<NUISANCE_END)
    file=WORK/'nuisance.txt'
    if file.exists(): model=lgb.Booster(model_file=str(file))
    else:
        model=lgb.train(dict(objective='binary',learning_rate=.065,num_leaves=31,min_data_in_leaf=512,lambda_l2=6,
                        max_bin=63,num_threads=6,verbosity=-1,force_col_wise=True,deterministic=True,seed=1103),
                        lgb.Dataset(nuisance_fields(stage),label=stage['target'].to_numpy(),weight=stage['w'].to_numpy(),
                                    categorical_feature=[0,1]),num_boost_round=140)
        model.save_model(str(file))
    users=stage['user_id'].unique()
    group=d.filter((pl.col('timestamp')>=NUISANCE_END)&(pl.col('timestamp')<DEMAND_END)&~pl.col('user_id').is_in(users.implode())).sort('feed_id','item_id')
    test=d.filter(pl.col('timestamp')>=DEMAND_END).sort('feed_id','item_id')
    assert len(set(test['user_id']).intersection(group['user_id']))==0 and len(set(test['user_id']).intersection(users))==0
    print('Nuisance fit',len(stage),'demand measurement',len(group),'future complete feeds',test['feed_id'].n_unique(),flush=True)
    return model,group,test,{'nuisance_feeds':stage['feed_id'].n_unique(),'nuisance_rows':len(stage),'nuisance_positives':stage['target'].sum(),
                           'demand_feeds':group['feed_id'].n_unique(),'demand_sampled_rows':len(group),'demand_positives':group['target'].sum(),
                           'demand_estimated_exposures':group['w'].sum(),'complete_later_rows':len(test),'complete_later_feeds':test['feed_id'].n_unique(),
                           'complete_later_positives':test['target'].sum()}


def permutation(d,prob):
    n=d['size'].to_numpy();pos=d['pos'].to_numpy();end=d['last'].to_numpy()-pos
    # Discovery rows in this set come strictly before either production or randomized evaluation.
    cat=d['category_id'].to_numpy().astype(np.int64); sid=d['sem'].to_numpy().astype(np.int64)
    f2=np.digitize(d['f2'].to_numpy(),[.016,.2,.4,.6,.8,.984])
    band=np.digitize(prob,[.003,.006,.012,.025,.05,.1,.2])
    size=np.digitize(n,[24,60,120]); tail=np.digitize(end,[1,3,12])
    code=((((cat*65+sid)*7+f2)*8+band)*4+size)*4+tail
    ix=np.argsort(code,kind='stable')
    # Random left and right row priorities within the same stratum generate uniform independent bijections.
    rng=np.random.default_rng(2738311)
    by_random=np.lexsort((rng.random(len(code)),code))
    perm=np.empty(len(code),np.int32);perm[ix]=by_random
    return perm


def base_axes(d):
    c=d['category_id'].to_numpy().astype(np.int64);s=d['sem'].to_numpy().astype(np.int64)
    f4=np.minimum((d['f4'].to_numpy()*4).astype(int),3)
    f5=np.minimum((d['f5'].to_numpy()*4).astype(int),3)
    return c,c*65+s,c*16+f4*4+f5


def hierarchy(d,perm=None):
    c,s,f=base_axes(d); mg=d['market'].to_numpy().astype(np.int64); bg=d['buyer'].to_numpy().astype(np.int64)
    if perm is not None: mg=mg[perm];bg=bg[perm]
    return {'c':c,'s':s,'f':f,
        'mc':(mg<<16)+c,'ms':(mg<<16)+s,'mf':(mg<<16)+f,
        'bc':(bg<<16)+c,'bs':(bg<<16)+s,'bf':(bg<<16)+f,
        'bmc':(bg<<36)+(mg<<16)+c},mg>0,bg>0


def lookup_table(values,obs,expected):
    keys,idx=np.unique(values,return_inverse=True)
    return keys,np.bincount(idx,weights=obs),np.bincount(idx,weights=expected)


def value(table,x,alpha):
    keys,ys,es=table
    hit=np.searchsorted(keys,x).clip(max=len(keys)-1)
    return np.where(keys[hit]==x,np.log((ys[hit]+alpha)/(es[hit]+alpha)),0.)


def demand_tables(d,p):
    y=d['target'].to_numpy()
    f=d['feed_id'].to_numpy(); start=np.r_[0,1+np.flatnonzero(np.diff(f))];n=np.diff(np.r_[start,len(f)])
    e=p*d['w'].to_numpy()
    e*=np.repeat(np.add.reduceat(y.astype(float),start)/np.add.reduceat(e,start),n)
    np.testing.assert_allclose(e.sum(),float(y.sum()),rtol=1e-7)
    perm=permutation(d,p)
    print('Matched source items reassigned to changed markets',float(np.mean(d['market'].to_numpy()[perm]!=d['market'].to_numpy())),flush=True)
    out={}
    for arm,variant in [('real',None),('donor',perm)]:
        axes,_,_=hierarchy(d,variant)
        out[arm]={k:lookup_table(x,y,e) for k,x in axes.items()}
    return out


def scores(d,table):
    axes,market,buyer=hierarchy(d)
    v={k:value(table[k],col,6 if len(k)==1 else (20 if k=='bmc' else 12)) for k,col in axes.items()}
    scale=lambda x: np.clip(x,-1.6,1.6)
    common=np.column_stack([v['c'],v['s']-v['c'],v['f']-v['c']])
    mc=market*scale(v['mc']-v['c']);bc=buyer*scale(v['bc']-v['c'])
    extra=np.column_stack((mc,market*scale(v['ms']-v['s']-mc),market*scale(v['mf']-v['f']-mc),
                           bc,buyer*scale(v['bs']-v['s']-bc),buyer*scale(v['bf']-v['f']-bc),
                           market*buyer*scale(v['bmc']-v['c']-mc-bc)))
    return common.astype(np.float32),extra.astype(np.float32)


def direct(common,extra):
    x=common@np.array([1.,.5,.35])
    if extra is not None: x+=extra@np.array([1.,.5,.35,.5,.35,.2,.25])
    return x


def metrics(d,ranks):
    feed=d['feed_id'].to_numpy();y=d['target'].to_numpy()
    nd={k:per_feed_ndcg(feed,y,v)[1] for k,v in ranks.items()}
    return {k:float(v.mean()) for k,v in nd.items()}


def run():
    d=pl.read_parquet(str(WORK/'train/*.parquet'))
    m,gr,hold,report=nuisance(d)
    del d
    pg=m.predict(nuisance_fields(gr),num_threads=6)
    tables=demand_tables(gr,pg)
    del gr,pg
    p=m.predict(nuisance_fields(hold),num_threads=6,raw_score=True)
    held_pred={'exposure_only':p}
    for k,t in tables.items():
        z,x=scores(hold,t)
        held_pred['direct_'+k]=direct(z,x)
        held_pred['only_market_signal_'+k]=direct(z,x)-direct(z,None)
        held_pred['exposure_plus_'+k]=p+direct(z,x)
    held_pred['direct_global']=direct(z,None)
    held_pred['exposure_plus_global']=p+direct(z,None)
    f,i=(hold[k].to_numpy() for k in ['feed_id','item_id'])
    report['later_production_ndcg']=metrics(hold,{k:ordinal(f,i,v) for k,v in held_pred.items()})
    val=pl.read_parquet(str(WORK/'val/*.parquet')).sort('feed_id','item_id')
    if not BASE.exists(): prepare()
    with np.load(BASE) as pack: base=dict(pack)
    for a,b in [('feed_id','feed'),('item_id','item'),('target','y')]: np.testing.assert_array_equal(val[a].to_numpy(),base[b])
    f,i,y,t=(base[k] for k in ['feed','item','y','t'])
    shared=[]
    values={}
    for arm,table in tables.items():
        c,x=scores(val,table);shared.append(c);values[arm]=x
    np.testing.assert_array_equal(shared[0],shared[1])
    c=shared[0]
    predictions={'current':base['ranks']}
    for arm,x in [('global',None),*list(values.items())]:
        predictions['direct_'+arm]=ordinal(f,i,direct(c,x))
        additive=logits(base,c if x is None else np.column_stack((c,x)),True)
        predictions['stack_'+arm]=ordinal(f,i,additive)
    scorer=official_scorer()
    for wave,mask in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        frame=val.filter(mask).select('feed_id','target')
        result={k:per_feed_ndcg(f[mask],y[mask],v[mask])[1] for k,v in predictions.items()}
        for k,v in predictions.items():
            off=scorer(frame.with_columns(pl.Series('score',v[mask],dtype=pl.Float32)))
            np.testing.assert_allclose(off['ndcg'],result[k].mean(),atol=1e-12,rtol=0)
        report[wave]={'feeds':len(result['current']),'ndcg':{k:float(v.mean()) for k,v in result.items()},'comparisons':{}}
        for left,right in [('stack_real','current'),('stack_real','stack_global'),('stack_real','stack_donor'),
                           ('direct_real','direct_global'),('direct_real','direct_donor')]:
            diff=result[left]-result[right]
            report[wave]['comparisons'][left+'_minus_'+right]={'delta':float(diff.mean()),'better':int((diff>1e-12).sum()),'worse':int((diff< -1e-12).sum())}
    (HERE/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


if __name__=='__main__': run()

from pathlib import Path
import json
import numpy as np
import polars as pl
from catboost import CatBoostRanker
from .fit import ARMS,augment,fill
from .stage import HERE,WORK,FEAT,FEATURES,CUTS
from ..organic_choices.evaluate import baselines
from ..exact_covisits.recent.release import HERE as COV, arrays,apply,depths
from ..choice_expert.evaluate import (FIT_END,TUNE_END,BINS,components,ranked_metrics,official_scorer,
                                      transfer,calibration,centered)

def source_scores(d,arms):
    f=d['feed_id'].to_numpy();x=d.select(FEATURES).to_numpy().astype('f4')
    st,n=components(f);bins=np.digitize(n,CUTS);tab=np.load(WORK/'quantiles.npy')
    np.testing.assert_array_equal(x[:,FEATURES.index('feed_size')],np.repeat(n,n))
    val={}
    for name in arms:
        model=CatBoostRanker().load_model(str(WORK/(name+'.cbm')))
        out={}
        # Blocks end exactly at feed boundaries. At each counterfactual mode normalize the fitted
        # QuerySoftMax utilities within the entire offer set, then integrate the choice probability.
        for j in range(0,len(st),768):
            stop=min(j+768,len(st));begin=st[j];end=(st[stop] if stop<len(st) else len(f))
            idx=slice(j,stop);size=n[idx];pos=st[idx]-begin
            rows=slice(begin,end);a=augment(x[rows],None)
            if name=='ordinary':
                out.setdefault(name,[]).append(model.predict(a,thread_count=2).astype('f4'))
                continue
            for p,policy in enumerate(['logged','random']):
                avg=np.zeros(len(a),dtype='f8')
                for q in range(tab.shape[2]):
                    v=np.repeat(tab[bins[idx],p,q],size)
                    # CatBoost freezes its zero-copy Fortran input for the duration of prediction.
                    a.setflags(write=True)
                    fill(a,v)
                    raw=model.predict(a,thread_count=2)
                    ex=np.exp(raw-np.repeat(np.maximum.reduceat(raw,pos),size))
                    avg+=ex/np.repeat(np.add.reduceat(ex,pos),size)
                logp=np.log(avg/tab.shape[2])
                # Remove arbitrary log-mass shifts for multi-branch contrasts.
                out.setdefault(name+'_'+policy,[]).append(centered(logp,pos,size).astype('f4'))
        for label,parts in out.items():val[label]=np.concatenate(parts)
        print('full-menu inference',name,flush=True)
    if 'ordinary' in val:
        val['ordinary']=centered(val['ordinary'].astype(float),st,n).astype('f4')
    return val

def predict():
    k=['feed_id','item_id','target']
    # No validation positions or observed candidate permutation is loaded.
    d=pl.read_parquet(str(FEAT/'val/*.parquet'),columns=[*k,*FEATURES]).sort('feed_id','item_id')
    val=source_scores(d,ARMS)
    d.select(k).write_parquet(WORK/'val-keys.parquet')
    np.savez(WORK/'val-scores.npz',**val)

def evaluate():
    raw,fit,_,archive,_=baselines()
    cols=['feed_id','item_id','target'];k=raw.select(cols)
    f,i,y,t=[raw[v].to_numpy() for v in [*cols,'timestamp']]
    ready=pl.read_parquet(WORK/'val-keys.parquet')
    assert ready.cast(k.schema).equals(k)
    k0,old,new=arrays('val'); assert k0.cast(k.select(cols[:2]).schema).equals(k.select(cols[:2]))
    receipt=json.loads((COV/'submission.json').read_text())
    base=apply(archive['choice_release'],old,new,f,receipt['calibration'])
    z=np.load(WORK/'val-scores.npz');source={k:z[k] for k in z.files}
    check=official_scorer();st,n=components(f);wts={};models={'incumbent':base}
    for arm in ('real','shuffled'):
        source[arm+'_shift']=source[arm+'_random']-source[arm+'_logged']
        source[arm+'_logged_vs_ordinary']=source[arm+'_logged']-source['ordinary']
        source[arm+'_random_vs_ordinary']=source[arm+'_random']-source['ordinary']
    def fixed(b,v,w):
        return (w['base']*b+w['expert']*(centered(v.astype(float),st,n)/w['scale'])).astype('f4')
    for name,v in list(source.items()):
        models[name],wts[name]=calibration(base.astype(float),v,y,f,fit,st,n)
        assert np.allclose(models[name],fixed(base.astype(float),v,wts[name]),rtol=0,atol=1e-6)
    for arm in ('real','shuffled'):
        # Isolate changing only deployment policy in the very same model at a fixed calibration.
        models[arm+'_random_fixed_logged_weights']=fixed(base.astype(float),source[arm+'_random'],wts[arm+'_logged'])
        models[arm+'_random_fixed_ordinary_weights']=fixed(base.astype(float),source[arm+'_random'],wts['ordinary'])
    bins=json.loads(BINS.read_text())['bins'];res={}
    refsig=['ordinary','real_logged','real_random','shuffled_logged','shuffled_random']
    segments_all=[('short',lambda size:size<=50),('middle',lambda size:(size>50)&(size<120)),('long',lambda size:size>=120)]
    pairs=[(name,'incumbent') for name in models if name!='incumbent']+[
        ('real_random','ordinary'),('real_random','shuffled_random'),('real_random','real_logged'),
        ('real_random_fixed_ordinary_weights','shuffled_random_fixed_ordinary_weights'),
        ('real_random_fixed_ordinary_weights','ordinary'),('real_logged','ordinary'),('real_logged','shuffled_logged'),('real_shift','shuffled_shift'),
        ('real_random_fixed_logged_weights','real_logged'),('shuffled_random_fixed_logged_weights','shuffled_logged')]
    for wave,m in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy=f[m],i[m],y[m];start,size=components(ff)
        nd,top,ranks={},{},{};raw_scores={};native={}
        for name,v in {**models,**{'native_'+q:source[q] for q in refsig}}.items():
            pred=v[m].astype('f4')
            nd[name],top[name]=ranked_metrics(pred,ff,ii,yy)
            ranks[name]=depths(pred,ff,ii,yy)
            full=check(pl.DataFrame(dict(feed_id=ff,target=yy,score=pred)))['ndcg']
            np.testing.assert_allclose(nd[name].mean(),full,rtol=0,atol=1e-12)
            raw_scores[name]=float(full)
        assert abs(raw_scores['incumbent']-receipt['waves'][wave]['choice_release']['all']['ndcg'])<1e-12
        con={}
        for a,b in pairs+[('native_real_random','native_real_logged'),('native_real_random','native_ordinary'),('native_real_random','native_shuffled_random')]:
            dv=nd[a]-nd[b];p=ranks[b];r=ranks[a]
            oldtop=yy[top[b]];ntop=yy[top[a]]
            con[a+'_vs_'+b]=dict(delta=float(dv.mean()),public_length_weighted=transfer(dv,size,bins),
                lengths={tag:float(dv[fn(size)].mean()) for tag,fn in segments_all},
                first_fixed=int(((ntop==1)&(oldtop==0)).sum()),first_lost=int(((ntop==0)&(oldtop==1)).sum()),
                deep_to_top10=int(((yy==1)&(p>30)&(r<=10)).sum()),top10_to_deep=int(((yy==1)&(r>30)&(p<=10)).sum()))
        res[wave]=dict(n=len(size),length_n={tag:int(fn(size).sum()) for tag,fn in segments_all},
                        ndcg=raw_scores,comparisons=con)
        print(wave,{k:round(u['delta'],6) for k,u in con.items() if k.endswith('incumbent')},flush=True)
    r=dict(calibration_feeds=int(np.unique(f[fit]).size),weights=wts,waves=res)
    (HERE/'results.json').write_text(json.dumps(r,indent=2)+'\n')

if __name__=='__main__':
    predict()
    evaluate()

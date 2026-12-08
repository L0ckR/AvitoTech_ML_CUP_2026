"""Transfer state projections to all official candidates with frozen OOF calibration."""
import json
import numpy as np
import polars as pl
from pathlib import Path
from ..choice_expert.evaluate import BINS,FIT_END,TUNE_END,components,calibration,ranked_metrics,official_scorer,transfer
from ..organic_choices.evaluate import baselines
from experiments.neural_fulltrain_20261117.compare import digest

HERE=Path(__file__).resolve().parent;WORK=Path('/tmp/avito-forecast-state-full')


def main():
    raw,fit,_,baseline,receipt=baselines()
    keys=['feed_id','item_id'];pred=pl.read_parquet(WORK/'validation.parquet').sort(keys)
    assert pred.select(keys).cast(raw.select(keys).schema).equals(raw.select(keys))
    f,i,y,t=[raw[k].to_numpy() for k in ('feed_id','item_id','target','timestamp')]
    a=baseline['choice_release'];st,sz=components(f)
    values={k:pred[k].to_numpy().astype(float) for k in ('full','history','permuted','recent','common','old')}
    assert all(np.isfinite(v).all() for v in values.values())
    with np.load(WORK/'val.npz') as val:
        ids=np.repeat(val['feed'],np.diff(val['offset']))
        mask=(np.linalg.norm(val['user'].astype('f4'),axis=1)>0)
        roster=pl.DataFrame({'feed_id':ids,'item_id':val['item'],'valid':np.repeat(mask,np.diff(val['offset']))&val['cand_has_vec']}).sort(keys)
    assert roster.select(keys).cast(raw.select(keys).schema).equals(raw.select(keys))
    active=roster['valid'].to_numpy();n=np.add.reduceat(active.astype(int),st);pop=n>0
    signals={'full_minus_history':values['full']-values['history'],'permuted_minus_history':values['permuted']-values['history'],
             'full_minus_permuted':values['full']-values['permuted'],'full_minus_common':values['full']-values['common'],**values}
    models={'release':a};weights={}
    for key,v in signals.items():
        z=np.where(active,v-np.repeat(np.add.reduceat(np.where(active,v,0.),st)/n.clip(1),sz),0.)
        _,w=calibration(a.astype(float),z,y,f,fit,st,sz);weights[key]=w
        s=a.copy();s[active]=(a[active].astype(float)+w['expert']*z[active]/(w['scale']*w['base'])).astype('f4')
        assert np.array_equal(s[~active],a[~active]);models[key]=s
    judge=official_scorer();bins=json.loads(BINS.read_text())['bins']
    out={'source':json.loads((HERE/'training.json').read_text()),'calibrations':weights,'old_oof_feeds':np.unique(f[fit]).size,
         'validation_input_sha256':digest(WORK/'validation.parquet'),'protocol_sha256':digest(HERE/'protocol.md'),'waves':{}}
    for wave,sel in (('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END),('pooled',t>FIT_END)):
        ff,ii,yy=f[sel],i[sel],y[sel];ss,ns=components(ff);nd={};top={}
        for k,v in models.items():
            s=v[sel];nd[k],top[k]=ranked_metrics(s,ff,ii,yy)
            if wave!='pooled' and k in ('release','full_minus_history','permuted_minus_history','full','history','permuted'):
                official=judge(pl.DataFrame({'feed_id':ff,'target':yy,'score':s}))
                np.testing.assert_allclose(nd[k].mean(),official['ndcg'],rtol=0,atol=1e-12)
        np.testing.assert_allclose(nd['release'].mean(),receipt['waves'][wave]['metrics']['add_personal_vs_intrinsic']['ndcg'],rtol=0,atol=1e-12)
        def contrast(a,b):
            d=nd[a]-nd[b];ta=yy[top[a]]>0;tb=yy[top[b]]>0
            return {'delta_ndcg':float(d.mean()),'delta_public_length_weights':transfer(d,ns,bins),
                    'helped':int((d>1e-12).sum()),'harmed':int((d< -1e-12).sum()),'top1_fixed':int((ta&~tb).sum()),'top1_lost':int((~ta&tb).sum())}
        contrasts={key+'_vs_release':contrast(key,'release') for key in signals}
        for l,r in (('full_minus_history','permuted_minus_history'),('full','history'),('full','permuted'),('full','old'),('full','recent')):
            contrasts[l+'_vs_'+r]=contrast(l,r)
        out['waves'][wave]={'feeds':len(ns),'active_feeds':int(pop[sel[st]].sum()),'ndcg':{k:float(v.mean()) for k,v in nd.items()},'contrasts':contrasts}
        print(wave,{k:round(contrasts[k]['delta_ndcg'],7) for k in ('full_minus_history_vs_release','permuted_minus_history_vs_release',
          'full_minus_history_vs_permuted_minus_history','full_vs_release','full_vs_history','full_vs_permuted')},flush=True)
    out['old_oof_feeds']=int(out['old_oof_feeds'])
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':main()

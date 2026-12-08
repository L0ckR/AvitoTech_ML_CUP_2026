"""OOF-only calibration and full-list transfer on prior-supported feeds with exact keep elsewhere."""
import json
from pathlib import Path

import numpy as np
import polars as pl
from .data import HERE,WORK
from ..choice_expert.evaluate import BINS,FIT_END,TUNE_END,calibration,components,official_scorer,ranked_metrics,transfer
from ..organic_choices.evaluate import baselines
from ..episode_return.evaluate import ceilings
from experiments.neural_fulltrain_20261117.compare import digest

SIGNALS=('own_against_swapped','own_residual','donor_residual','separate_model_contrast','current_slate','own_common_lag')
EP=Path('/tmp/avito-episode-return/ranking.parquet')


def theme_hits(df,baseline,episode,raw):
    # All models compete for the exact same scored topics. Keep feeds whose true positives are all outside as misses.
    # Displayed baseline probability mass integrates each individual item's strong pre-existing score.
    q=df.with_columns(pl.Series('baseline_mass',np.exp(np.clip(baseline,-30.,30.))),
             pl.Series('episode_supported',episode['covered'].to_numpy()),pl.Series('episode_prior',episode['prob_base'].to_numpy()),
             pl.Series('episode_real',episode['prob_real'].to_numpy()),pl.Series('target',raw['target'].to_numpy()))
    q=q.filter(pl.col('eligible'))
    modelnames=['current','own','donor','own_swapped']
    tab=q.group_by('feed_id','node').agg(pl.len().alias('n'),pl.col('baseline_mass').sum(),pl.col('target').sum().alias('positives'),
            pl.col('episode_supported').first(),pl.col('episode_prior').first(),pl.col('episode_real').first(),
            *[pl.col(k).first() for k in modelnames])
    tab=tab.with_columns(*[(pl.col(k)+pl.col('n').log()).alias(k) for k in modelnames])
    def best(k,data):
        return (data.sort(['feed_id',k,'node'],descending=[False,True,False]).unique('feed_id',keep='first',maintain_order=True)
                .select('feed_id',(pl.col('positives')>0).alias(k+'_hit'),pl.col('node').alias(k+'_node')))
    a=best('baseline_mass',tab)
    for k in modelnames:a=a.join(best(k,tab),on='feed_id',validate='1:1')
    hist=tab.filter(pl.col('episode_supported'))
    for k in ('episode_prior','episode_real'):a=a.join(best(k,hist),on='feed_id',how='left',validate='1:1')
    return a


def head_diagnostics(feeds,q):
    q=q.filter(pl.col('feed_id').is_in(pl.Series(feeds).implode()))
    ans={'eligible_feeds':len(q),'hits':{k:int(q[k+'_hit'].sum()) for k in ('baseline_mass','current','own','donor','own_swapped','episode_prior','episode_real')}}
    for left,right in (('current','donor'),('baseline_mass','episode_real'),('episode_prior','episode_real')):
        sub=q.filter(pl.col(left+'_hit').is_not_null()&pl.col(right+'_hit').is_not_null()&~pl.col(left+'_hit')&~pl.col(right+'_hit'))
        ans[left+'_and_'+right+'_wrong']={'feeds':len(sub),'own_recovers':int(sub['own_hit'].sum()),'donor_recovers':int(sub['donor_hit'].sum()),
                'swapping_same_model_recovers':int(sub['own_swapped_hit'].sum()),'current_recovers':int(sub['current_hit'].sum())}
    return ans


def main():
    raw,fit,_,bas,receipt=baselines()
    frame=pl.read_parquet(WORK/'candidates.parquet').sort('feed_id','item_id')
    keys=['feed_id','item_id'];assert frame.select(keys).cast(raw.select(keys).schema).equals(raw.select(keys))
    pred=pl.read_parquet(WORK/'predictions.parquet')
    frame=frame.join(pred,on=['feed_id','node'],how='left',validate='m:1',maintain_order='left')
    assert frame.select(keys).cast(raw.select(keys).schema).equals(raw.select(keys))
    frame=frame.with_columns((pl.col('paired')&~pl.col('repeat_id')&(pl.col('node')>=0)&pl.col('own').is_not_null()).alias('eligible'))
    f,t,i,y=[raw[k].to_numpy() for k in ('feed_id','timestamp','item_id','target')]
    st,sz=components(f);eligible=frame['eligible'].to_numpy();nodes=frame['node'].fill_null(-1).to_numpy()
    n=np.add.reduceat(eligible.astype(int),st);gate=n>0
    training=json.loads((HERE/'training.json').read_text())
    paired_frame=pl.read_parquet(WORK/'val-pairs.parquet',columns=['feed_id','timestamp','prior_timestamp'])
    short_feed=paired_frame.filter(pl.col('timestamp')-pl.col('prior_timestamp')<=training['lag_limit_seconds'])['feed_id'].to_numpy()
    inrange=np.isin(f,short_feed)
    anchor=bas['choice_release'];old=fit&np.repeat(gate,sz)
    episode=pl.read_parquet(EP).sort(keys);assert episode.select(keys).cast(raw.select(keys).schema).equals(raw.select(keys))
    diagnostic=theme_hits(frame,anchor,episode,raw)
    src={k:frame[k].fill_null(0.).to_numpy().astype(float) for k in ('current','own','donor','own_swapped')}
    rawsig=dict(own_against_swapped=src['own']-src['own_swapped'],own_residual=src['own']-src['current'],donor_residual=src['donor']-src['current'],
                separate_model_contrast=src['own']-src['donor'],current_slate=src['current'])
    rawsig['own_common_lag']=np.where(inrange,rawsig['own_against_swapped'],0.)
    scores={'release':anchor};weights={};signals={}
    for k,x in rawsig.items():
        assert np.isfinite(x).all()
        adj=np.repeat(np.add.reduceat(np.where(eligible,x,0.),st)/n.clip(1),sz)
        v=np.where(eligible,x-adj,0.);signals[k]=v
        _,w=calibration(anchor.astype(float),v,y,f,old&inrange if k=='own_common_lag' else old,st,sz);weights[k]=w
        # Equivalent per-feed ordering to the two-coefficient fit. Baseline scores themselves stay untouched outside coverage.
        s=anchor.copy();s[eligible]=(anchor[eligible].astype(float)+w['expert']/(w['base']*w['scale'])*v[eligible]).astype('f4')
        assert np.array_equal(s[~eligible],anchor[~eligible]);scores[k]=s
    bins=json.loads(BINS.read_text())['bins'];judge=official_scorer()
    report={'source':training,'protocol_sha256':digest(HERE/'protocol.md'),
         'input_sha256':digest(WORK/'predictions.parquet'),'evaluated_fit_feeds':int(np.unique(f[old]).size),'old_candidate_rows_within_paired_feeds':int(old.sum()),
         'weights':weights,'waves':{}}
    for w,sel in (('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END),('pooled',t>FIT_END)):
        ff,yy,ii=f[sel],y[sel],i[sel];ss,ns=components(ff)
        pair=gate[sel[st]];mask=eligible[sel];common=inrange[st][sel[st]]&pair
        nd={};top={}
        for k,s in scores.items():
            nd[k],top[k]=ranked_metrics(s[sel],ff,ii,yy)
            if w!='pooled':
                ref=judge(pl.DataFrame({'feed_id':ff,'target':yy,'score':s[sel]}))
                np.testing.assert_allclose(ref['ndcg'],nd[k].mean(),rtol=0,atol=1e-12)
        np.testing.assert_allclose(nd['release'].mean(),receipt['waves'][w]['metrics']['add_personal_vs_intrinsic']['ndcg'],atol=1e-12,rtol=0)
        br,lo,hi,const=ceilings(anchor[sel],ii,yy,nodes[sel],mask,{k:v[sel] for k,v in signals.items()},ss,ns)
        np.testing.assert_allclose(br,nd['release'],atol=1e-12,rtol=0)
        assert all(const.values())
        def comp(a,b):
            d=nd[a]-nd[b]
            return {'delta_ndcg':float(d.mean()),'delta_on_paired_feeds':float(d[pair].mean()),'delta_common_lag_paired':float(d[common].mean()),'delta_extrapolated_lag_paired':float(d[pair&~common].mean()),'delta_public_length_weights':transfer(d,ns,bins),
                    'improved':int((d>1e-12).sum()),'worse':int((d< -1e-12).sum()),
                    'first_fixed':int(((yy[top[a]]>0)&(yy[top[b]]==0)).sum()),'first_lost':int(((yy[top[a]]==0)&(yy[top[b]]>0)).sum())}
        compared={k+'_vs_release':comp(k,'release') for k in SIGNALS}
        compared['own_residual_vs_donor_residual']=comp('own_residual','donor_residual')
        compared['own_against_swapped_vs_current_slate']=comp('own_against_swapped','current_slate')
        report['waves'][w]={'feeds':len(ns),'paired_feeds':int(pair.sum()),'lag_in_production_support':int(common.sum()),'eligible_rows':int(mask.sum()),'eligible_positives':int(yy[mask].sum()),
            'ndcg':{k:float(v.mean()) for k,v in nd.items()},'comparisons':compared,'theme_predictions':head_diagnostics(ff[ss],diagnostic),
            'oracle_one_topic_to_top_or_bottom':float((lo-br).mean()),'oracle_free_interleaving_bound':float((hi-br).mean())}
        print(w,'paired',pair.sum(),{k:round(v['delta_ndcg'],7) for k,v in compared.items()},flush=True)
    (HERE/'results.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()

"""Frozen transfer onto full official NDCG with buyer-disjoint OOF coefficients."""
import json
import numpy as np
import polars as pl
from .codebook import HERE,WORK
from .model import calendar,lookup
from .stage import cohort,topics
from ..choice_expert.data import WORK as CHOICE
from ..choice_expert.evaluate import FIT_END,TUNE_END,BINS,components,centered,ranked_metrics,official_scorer,transfer
from ..exact_covisits.recent.evaluate import arrays
from ..exact_covisits.recent.release import apply,HERE as RECENT,depths
from ..exact_covisits.release.features import VAL,TEST
from ..organic_choices.evaluate import baselines
from ..cross_category_audience.evaluate import combine


def main():
    raw,fit,_,rank,_=baselines();keys,old,new=arrays('val')
    assert keys.cast(raw.select('feed_id','item_id').schema).equals(raw.select('feed_id','item_id'))
    f,ts,i,y=(raw[k].to_numpy() for k in ['feed_id','timestamp','item_id','target'])
    st,n=components(f)
    recent=json.loads((RECENT/'results.json').read_text())
    base=apply(rank['choice_release'],old,new,f,recent['weights']['two_weights'])
    with np.load(CHOICE/'val.npz') as data:
        np.testing.assert_array_equal(data['item'],i);np.testing.assert_array_equal(data['feed'],f[st])
        topic=topics(data['cand_idx'],data['cat'],np.load(WORK/'val-sid.npy',mmap_mode='r'))
    meta=(pl.scan_parquet(str(VAL/'*.parquet')).select('feed_id',pl.col('history__category_id').list.first().fill_null(-1).alias('hist'))
          .collect().sort('feed_id'))
    np.testing.assert_array_equal(meta['feed_id'],f[st])
    day,dow,phase=calendar(ts);h=np.repeat(cohort(meta['hist'].to_numpy()),n)
    out={};scores={'base':base};weights={};models={}
    for name in ['real','shuffle']:
        with np.load(WORK/f'{name}.npz') as data: m={k:data[k] for k in data.files}
        models[name]=m
        x=[lookup(m,k,dow,h,phase,topic) for k in ['offer','choice']]
        for arm,feature in [('both',x),('offer',x[:1]),('choice',x[1:])]:
            label=name+'_'+arm
            scores[label],weights[label]=combine(base.astype(float),feature,y,fit,f)
    metric=official_scorer();bins=json.loads(BINS.read_text())['bins']
    for w,mask in [('early',(ts>FIT_END)&(ts<=TUNE_END)),('late',ts>TUNE_END)]:
        ff,ii,yy=f[mask],i[mask],y[mask];starts,nn=components(ff);ref,bt=ranked_metrics(base[mask],ff,ii,yy)
        np.testing.assert_allclose(ref.mean(),recent['waves'][w]['versus_base']['two_weights']['ndcg'],atol=1e-12,rtol=0)
        raw_depth=depths(base[mask],ff,ii,yy);nd={};ss={}
        for label,pr in scores.items():
            pred=pr[mask];nd[label],top=ranked_metrics(pred,ff,ii,yy);md=nd[label]-ref
            np.testing.assert_allclose(metric(pl.DataFrame({'feed_id':ff,'target':yy,'score':pred}))['ndcg'],nd[label].mean(),atol=1e-12,rtol=0)
            r=depths(pred,ff,ii,yy)
            ss[label]=dict(ndcg=float(nd[label].mean()),delta=float(md.mean()),public_weighted=transfer(md,nn,bins),
                           improved=int((md>1e-12).sum()),harmed=int((md< -1e-12).sum()),
                           first_helped=int(((yy[top]>0)&(yy[bt]==0)).sum()),first_harmed=int(((yy[top]==0)&(yy[bt]>0)).sum()),
                           from_below30_to_top10=int(((raw_depth>30)&(r<=10)&(yy>0)).sum()),
                           from_top10_to_below30=int(((r>30)&(raw_depth<=10)&(yy>0)).sum()))
        # This optimistic bound selects the most favorable clock phase independently on every feed using the labels.
        best=ref.copy();m=models['real'];weight=weights['real_both']
        for hour in range(6):
            x=[centered(lookup(m,k,dow[mask],h[mask],np.full(mask.sum(),hour),topic[mask]).astype(float),starts,nn) for k in ['offer','choice']]
            wp=np.asarray(weight['coef']);sd=np.asarray(weight['scale'])
            alt=base[mask].astype(float)*wp[0]+x[0]*(wp[1]/sd[0])+x[1]*(wp[2]/sd[1])
            alt_nd,_=ranked_metrics(alt,ff,ii,yy);best=np.maximum(best,alt_nd)
        out[w]={'feeds':len(ref),'scores':ss,'full_minus_placebo':float((nd['real_both']-nd['shuffle_both']).mean()),
                'oracle_true_weighted_6_phase_or_keep_gain':float((best-ref).mean()),'rows_with_topics':float((topic[mask]>=0).mean()),
                'days_hours_counts':pl.DataFrame({'day':day[mask][starts],'hour':((ts[mask][starts].astype('i8')+10800)%86400)//3600})
                .group_by('day','hour').len().sort('day','hour').to_dicts()}
    t=pl.scan_parquet(str(TEST/'*.parquet')).select('timestamp').collect()['timestamp'].to_numpy()
    _,week,hour=calendar(t)
    report={'weights':weights,'waves':out,'test_timing':{'feeds':len(t),'weekend':int(week.sum()),'weekday':int((week==0).sum()),
                                                         'hour_buckets':np.bincount(hour,minlength=6).tolist()}}
    (HERE/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print({w:{k:r['delta'] for k,r in s['scores'].items()} for w,s in out.items()},flush=True)

if __name__=='__main__':
    main()

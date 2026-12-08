"""Official full-slate scoring of recovered levers against the fixed two-period ranker."""
import json
import numpy as np
import polars as pl
from .stage import HERE,WORK
from .memory import ARMS
from ..exact_covisits.recent.evaluate import arrays
from ..exact_covisits.recent.release import apply,HERE as RECENT,depths
from ..organic_choices.evaluate import baselines
from ..choice_expert.evaluate import BINS,FIT_END,TUNE_END,components,centered,ranked_metrics,official_scorer,transfer


def main():
    raw,fit,_,models,rec=baselines()
    keys,old,new=arrays('val')
    assert keys.cast(raw.select('feed_id','item_id').schema).equals(raw.select('feed_id','item_id'))
    f,t,i,y=(raw[k].to_numpy() for k in ['feed_id','timestamp','item_id','target'])
    weights=json.loads((RECENT/'results.json').read_text())['weights']['two_weights']
    base=apply(models['choice_release'],old,new,f,weights)
    w=rec['weights']['personal_vs_intrinsic']
    mult=weights['coef'][0]*w['expert']/w['scale']
    a,n=components(f)
    with np.load(WORK/'memory-val.npz') as m:
        np.testing.assert_array_equal(m['feed'],f[a]);np.testing.assert_array_equal(m['item'],i)
        h={k:m[k] for k in ['slots','old_ids','aligned','actual_slots','exact','verified']}
    changes=np.load(WORK/'personal_changes.npy')
    assert changes.shape==(len(f),3) and np.isfinite(changes).all()
    assert not changes[np.repeat(h['slots']==0,n)].any()
    scores={'baseline':base}
    for j,arm in enumerate(ARMS):
        scores[arm]=(base+mult*centered(changes[:,j].astype(float),a,n)).astype('f4')
    for src in ['exact','verified']:
        scores['oracle_'+src]=np.where(h[src],np.where(y>0,1e4,-1e4),base)
    bins=json.loads(BINS.read_text())['bins'];out={}
    for wave,mask in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        f0,i0,y0=f[mask],i[mask],y[mask]
        starts,sizes=components(f0)
        ref,bt=ranked_metrics(base[mask],f0,i0,y0)
        depth=depths(base[mask],f0,i0,y0)
        fmask=mask[a]
        eligible=h['slots'][fmask]>0
        archive=h['old_ids'][fmask]>0
        row={'n_feeds':len(ref),'n_eligible':int(eligible.sum()),'n_any_novel':int(archive.sum()),
             'n_anchored':int((h['aligned'][fmask]>0).sum()),'n_own_applicable':int((h['actual_slots'][fmask]>0).sum()),
             'baseline':float(ref.mean()),'metrics':{}}
        nds={}
        for arm,score in scores.items():
            nd,top=ranked_metrics(score[mask],f0,i0,y0);nds[arm]=nd
            sig=official_scorer()(pl.DataFrame(dict(feed_id=f0,target=y0,score=score[mask].astype('f4'))))['ndcg']
            np.testing.assert_allclose(sig,nd.mean(),rtol=0,atol=1e-12)
            delta=nd-ref
            row['metrics'][arm]=dict(ndcg=float(nd.mean()),delta=float(delta.mean()),public_weighted=transfer(delta,sizes,bins),
                 delta_eligible=float(delta[eligible].mean()),helped=int((delta>1e-12).sum()),harmed=int((delta< -1e-12).sum()),
                 first_fixed=int(((y0[top]>0)&(y0[bt]==0)).sum()),first_lost=int(((y0[top]==0)&(y0[bt]>0)).sum()))
        row['archive_minus_controls']={k:float((nds['archive']-nds[k]).mean()) for k in ['current','foreign']}
        for name in ['exact','verified']:
            hit=h[name][mask]
            row[name]={'rows':int(hit.sum()),'positive':int((hit&(y0>0)).sum()),
                       'positives_below_30':int((hit&(y0>0)&(depth>30)).sum()),'feeds':int(np.maximum.reduceat(hit,starts).sum())}
        for name,ones in [('archive_coverage_oracle',archive),('eligible_coverage_oracle',eligible)]:
            d=np.where(ones,1-ref,0)
            row[name]={'delta':float(d.mean()),'public_weighted':transfer(d,sizes,bins)}
        out[wave]=row
    (HERE/'results.json').write_text(json.dumps(dict(frozen_multiplier=mult,waves=out),indent=2)+'\n')
    print(json.dumps(out),flush=True)


if __name__=='__main__':
    main()

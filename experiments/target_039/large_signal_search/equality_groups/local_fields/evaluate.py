"""Fit on an earlier wave and compare exact, matched-shuffled and base ranks."""
import json
import numpy as np
import polars as pl
from .features import HERE,WORK,BOUNDS
from ...personal_matrix.evaluate import BASE,train_predict
from ....learner.fit import TUNE_END
from ....position_permutation.refit.evaluate import official_scorer
from experiments.neural_fulltrain_20261117.compare import per_feed_ndcg


def choices(base,features):
    """Compare equal-field positives with a hard negative from that group of the same category."""
    raw=pl.scan_parquet('/tmp/avito-model-plan/real_val/impressions/*.parquet').select(
          'feed_id','item_id','category_id').explode('item_id','category_id').sort('feed_id','item_id').collect()
    np.testing.assert_array_equal(raw['item_id'],base['item'])
    cat=raw['category_id'].to_numpy()
    f=base['feed'];y=base['y'];rank=base['ranks'];sz=base['size']; t=base['t']
    starts=np.r_[0,1+np.flatnonzero(np.diff(f)),len(f)]
    out={}
    for field,j in [('f1',0),('f2',1)]:
        value=base['raw'][:,j]; lo,hi=BOUNDS[field]
        feats=features[field+'_real']; sham=features[field+'_near']
        rows={}
        for a,b in zip(starts[:-1],starts[1:]):
            if not base['held'][a]:continue
            wave='early' if t[a]<=TUNE_END else 'late'
            for p in a+np.flatnonzero((y[a:b]>0)&(value[a:b]>lo)&(value[a:b]<hi)):
                competitors=a+np.flatnonzero((value[a:b]==value[p])&(cat[a:b]==cat[p])&(y[a:b]==0))
                if not len(competitors): continue
                gap=np.abs(rank[competitors]-rank[p])
                closest=competitors[np.argmin(gap)]
                # Direct score: candidate affinity to the historical anchor picked by its siblings.
                for name,score in [('real',feats),('near_shuffle',sham)]:
                    pref=score[p,5]-score[closest,5]
                    direction=np.sign(pref)
                    rows.setdefault(wave,{}).setdefault(name,[]).append((direction,int(rank[p]>rank[closest]),gap.min()/sz[p]))
        for wave,arms in rows.items():
            dd={}
            for arm,rec in arms.items():
                z=np.array(rec)
                none=z[:,0]==0
                dd[arm]=dict(pairs=len(z),accuracy=float(np.mean(.5+.5*z[:,0])),ties=int(none.sum()),anchor_wins=int(np.sum(z[:,1])),
                  rescues=int(np.sum((z[:,0]>0)&(z[:,1]==0))),damages=int(np.sum((z[:,0]<0)&(z[:,1]>0))),median_rank_gap_fraction=float(np.median(z[:,2])))
            out.setdefault(field,{})[wave]=dd
    return out


def main():
    with np.load(BASE) as pack:
        base={k:pack[k] for k in pack}
    with np.load(WORK/'features.npz') as pack:
        features={k:pack[k] for k in pack}
    common=np.column_stack((base['raw'],base['percentile'],base['size'],base['anchor'],features['common'])).astype('float32')
    key=base['held'];results={'incumbent':base['ranks'][key]}
    for arm,k in [('raw',[]),('f1',['f1_real']),('f1_shuffled',['f1_near']),('f2',['f2_real']),
                  ('f2_shuffled',['f2_near']),('combined',['f1_real','f2_real']),('combined_shuffled',['f1_near','f2_near'])]:
        feat=np.column_stack([common]+[features[v] for v in k])
        results[arm]=train_predict(feat,base,True)
        print(arm,flush=True)
    for field in ('f1','f2'):results['oracle_'+field]=features['oracle_'+field][key]
    judge=official_scorer()
    report={'fit_feeds':int(len(np.unique(base['feed'][base['fit']]))),'hard_same_bucket_pairs':choices(base,features),'waves':{}}
    for w,mask in [('early',base['t'][key]<=TUNE_END),('late',base['t'][key]>TUNE_END)]:
        f=base['feed'][key][mask];y=base['y'][key][mask];size=base['size'][key][mask]
        frame=pl.DataFrame({'feed_id':f,'target':y}); per={}
        for arm,v in results.items():
            _,s=per_feed_ndcg(f,y,v[mask]);m=judge(frame.with_columns(pl.Series('score',v[mask])))
            np.testing.assert_allclose(m['ndcg'],s.mean(),rtol=0,atol=1e-12);per[arm]=s
        means={k:float(v.mean()) for k,v in per.items()}
        comp={}
        for field in ('f1','f2','combined'):
            s=per[field]; diff=s-per['incumbent']
            comp[field]=dict(vs_shuffled=float((s-per[field+'_shuffled']).mean()),vs_init=float(diff.mean()),vs_raw=float((s-per['raw']).mean()),
                   improved=int((diff>1e-12).sum()),worsened=int((diff< -1e-12).sum()),
                   top_changes=int(((results[field][mask]==size)&(results['incumbent'][mask]!=size)).sum()))
        report['waves'][w]=dict(n=len(per['raw']),ndcg=means,comparisons=comp,
                  within_group_oracle_delta={k:means['oracle_'+k]-means['incumbent'] for k in ('f1','f2')})
    (HERE/'ranking.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)

if __name__=='__main__': main()

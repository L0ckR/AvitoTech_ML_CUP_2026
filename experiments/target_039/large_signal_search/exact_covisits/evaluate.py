"""Measure support, conditional ranking and full NDCG of exact historical co-visits."""
import json

import numpy as np
import polars as pl

from ..choice_expert.evaluate import FIT_END,TUNE_END,calibration,components,official_scorer,ranked_metrics
from ..organic_choices.evaluate import baselines
from .data import FILES,HERE,KEY,ID,SHARED,WORK

COLS=['degree','witnesses','strength','nearby','shuffled','next','target_type']


def feature(m, ordered='nearby'):
    x=dict(zip(COLS,m.T))
    strength=x['strength']+2*x[ordered]+x['target_type']
    return np.log1p(8*strength/np.sqrt(1+x['degree']))


def source(frame, raw):
    # Pair within category and logged position. Where possible match a negative with similar popularity.
    ids=frame[KEY].unique().implode()
    cols=[ID,'pos','target','category_id']
    pos=(pl.scan_parquet(FILES).select(KEY,*cols).filter(pl.col(KEY).is_in(ids))
         .explode(*cols).group_by(KEY,ID,'target','category_id').agg(pl.col('pos').min()).collect())
    data=frame.with_row_index('seq').join(pos,on=[KEY,ID,'target','category_id'],how='left',validate='m:1').sort('seq')
    assert not data['pos'].null_count()
    p,y,cat,items,q=[data[k].to_numpy() for k in ['pos','target','category_id',ID,'q']]
    s={'actual':feature(raw[:,0]),'positions_shuffled':feature(raw[:,0],'shuffled'),
       'buyer_substituted':feature(raw[:,1]),'popularity':np.log1p(raw[:,0,0])}
    pairs=[]
    st,sz=components(q)
    for a,n in zip(st,sz):
        index=np.arange(a,a+n)
        positive=index[y[index]==1]; negative=index[y[index]==0]
        best=None
        for k in positive:
            options=negative[(items[negative]!=items[k])&(cat[negative]==cat[k])&(np.abs(p[negative]-p[k])<=5)]
            if not len(options):continue
            dep=np.abs(p[options]-p[k]); pop=np.abs(s['popularity'][options]-s['popularity'][k])
            j=options[np.lexsort((items[options],pop,dep))[0]]
            obj=(abs(int(p[j])-int(p[k])),abs(s['popularity'][j]-s['popularity'][k]),int(items[j]),k,j)
            if best is None or obj<best:best=obj
        if best:pairs.append(best[-2:])
    pp,nn=np.asarray(pairs).T
    out={}
    for k,g in [('all',np.ones(len(pp),bool)),('at_least_one_supported',(raw[pp,0,1]+raw[nn,0,1])>0),
                ('both_supported',(raw[pp,0,1]*raw[nn,0,1])>0)]:
        a,b=pp[g],nn[g]
        out[k]={'buyers':len(a),'accuracy':{tag:float(((v[a]>v[b])+.5*(v[a]==v[b])).mean()) if len(a) else None for tag,v in s.items()}}
    return out


def run():
    frame=pl.read_parquet(SHARED/'query.parquet')
    full=np.fromfile(WORK/'scores.bin',dtype='f4').reshape(-1,2,len(COLS))
    assert len(full)==len(frame) and np.array_equal(full[:,0,0],full[:,1,0])
    assert np.all(full[:,:,1]<=full[:,:,0]) and np.all(full[:,:,3]<=full[:,:,2]+1e-7)
    held=(frame['wave']=='h').to_numpy()
    paired=source(frame.filter(pl.Series(held)),full[held])
    raw,fit,_,sources,receipt=baselines()
    off=frame.filter(pl.Series(~held))
    assert off.select(KEY,ID).equals(raw.select(KEY,ID).cast(off.select(KEY,ID).schema)) and np.array_equal(off['target'],raw['target'])
    x=full[~held]
    feat={'real':feature(x[:,0]),'position_shuffle':feature(x[:,0],'shuffled'),
          'buyer_substituted':feature(x[:,1]),'popularity':np.log1p(x[:,0,0]),
          'any_witness':(x[:,0,1]>0).astype('f4')}
    y,f,ii,t=[raw[k].to_numpy() for k in ('target',KEY,ID,'timestamp')]
    base=sources['choice_release'];st,sz=components(f);sc={'base':base};coeff={}
    for k,v in feat.items():
        sc[k],coeff[k]=calibration(base.astype(float),v,y,f,fit,st,sz)
    judge=official_scorer()
    out={}
    for wave,ok in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,i,v=f[ok],ii[ok],y[ok];s,n=components(ff)
        nd={};top={}
        for k,score in sc.items():
            ss=score[ok];nd[k],top[k]=ranked_metrics(ss,ff,i,v)
            np.testing.assert_allclose(judge(pl.DataFrame(dict(feed_id=ff,target=v,score=ss)))['ndcg'],nd[k].mean(),atol=1e-12,rtol=0)
        np.testing.assert_allclose(nd['base'].mean(),receipt['waves'][wave]['metrics']['add_personal_vs_intrinsic']['ndcg'],atol=1e-12,rtol=0)
        order=np.lexsort((i,v,-base[ok],ff));rank=np.empty(len(order),'i4')
        rank[order]=np.arange(len(order))-np.repeat(s,n)+1
        first=np.minimum.reduceat(np.where(v>0,rank,rank.max()+1),s)
        pair=x[ok,0,1]>0
        ids=np.maximum.reduceat(np.where((v>0)&pair,rank,0),s)
        discount=1/np.log2(np.arange(n.max())+2)
        idcg=np.r_[0.,np.cumsum(discount)][np.add.reduceat(v,s).astype(int)]
        deep=(first>30)&(ids>30)
        gain=np.zeros(len(s))
        gain[deep]=(1-discount[ids[deep]-1])/idcg[deep]
        ceiling_order=np.where(v[order]&pair[order],2,np.where(pair[order],0,1))
        segment=np.lexsort((np.arange(len(v)), -ceiling_order,ff[order]))
        value=np.add.reduceat(v[order][segment]*discount[np.arange(len(v))-np.repeat(s,n)],s)/idcg
        assert np.min(value-nd['base'])>=-1e-12
        def cmp(a,b):
            z=nd[a]-nd[b]
            return dict(ndcg=float(nd[a].mean()),delta=float(z.mean()),improved=int((z>1e-12).sum()),harmed=int((z< -1e-12).sum()),
                        first_fixed=int(((v[top[a]]==1)&(v[top[b]]==0)).sum()),first_lost=int(((v[top[a]]==0)&(v[top[b]]==1)).sum()))
        report={k:cmp(k,'base') for k in sc if k!='base'}
        comparisons={k:cmp('real',k) for k in ['position_shuffle','buyer_substituted','popularity']}
        out[wave]=dict(feeds=len(s),candidate_rows=len(v),positives=int(v.sum()),supported_candidates=int(pair.sum()),
            supported_feeds=int(np.maximum.reduceat(pair,s).sum()),supported_positives=int((pair&(v>0)).sum()),
            covered_prevalence=float(v[pair].mean()) if pair.any() else None,all_prevalence=float(v.mean()),
            covered_candidates_other_profile=int((x[ok,1,1]>0).sum()),covered_positives_other_profile=int(((x[ok,1,1]>0)&(v>0)).sum()),
            no_positive_above_31=int((first>30).sum()),that_subset_recoverable=int(deep.sum()),
            one_hit_from_31_gain_per_all_feed=float(gain.mean()),oracle_all_covered_free_uncovered_fixed=float((value-nd['base']).mean()),
            base=float(nd['base'].mean()),variants=report,real_compared=comparisons)
    allres={'ordinary_matched_pairs':paired,'fit_feeds':int(np.unique(f[fit]).size),'coefficients':coeff,'official':out}
    (HERE/'results.json').write_text(json.dumps(allres,indent=2,allow_nan=False)+'\n')
    for w,z in out.items():print(w,z['supported_candidates'],z['supported_positives'],z['that_subset_recoverable'],z['one_hit_from_31_gain_per_all_feed'],z['variants']['real'],flush=True)
if __name__=='__main__':run()

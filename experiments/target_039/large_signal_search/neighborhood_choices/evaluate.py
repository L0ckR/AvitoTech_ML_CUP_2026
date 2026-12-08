"""Test the direction of organic topic changes and frozen full-slate transfer."""
from pathlib import Path
import json
import numpy as np
import polars as pl
from .pack import WORK,HERE,SHARED,FILES
from ..organic_choices.evaluate import baselines
from ..choice_expert.evaluate import calibration,ranked_metrics,official_scorer,components,BINS,FIT_END,TUNE_END,transfer
from ..exact_covisits.recent.release import apply as apply_release
from ..exact_covisits.recent.evaluate import arrays as release_arrays
from ..exact_covisits.audit.replay import gains

RECEIPT=HERE.parent/'exact_covisits/recent/submission.json'

def scores(z):
    a,b,r=z[:,4:7].T;c,d,s=z[:,7:10].T;cat_a,cat_b,cat_r=z[:,10:13].T;cat_c,cat_d,_=z[:,13:16].T
    weight=np.sqrt(z[:,0]/(z[:,0]+4))
    signed=lambda a,b:(a-b)/np.sqrt(.0075+a+b)
    if np.any(z[:,0]>z[:,1]):raise RuntimeError('A matched voter pair was counted more than once')
    inside=lambda x,y,cx,cy:weight*np.sqrt((cx+cy)/2)*signed(x/(.03+cx),y/(.03+cy))
    test_new=(z[:,2]==0)
    shifts=z[:,16:22]
    return dict(novel_switch=weight*test_new*(shifts[:,0]-shifts[:,1]),novel_switch_shuffled=weight*test_new*(2*shifts[:,2]-shifts[:,0]-shifts[:,1]),novel_switch_single=weight*test_new*(shifts[:,3]-shifts[:,4]),after_before=weight*signed(a,b),within_category=inside(a,b,cat_a,cat_b),within_category_single=inside(c,d,cat_c,cat_d),within_category_shuffled=inside(r,(a+b-r).clip(0),cat_r,(cat_a+cat_b-cat_r).clip(0)),
                donor_window_swapped=weight*(2*r-a-b)/np.sqrt(.0075+a+b),
                single_anchor=weight*signed(c,d),multi_minus_single=weight*(signed(a,b)-signed(c,d)),
                next_topic=weight*np.sqrt(a),previous_topic=weight*np.sqrt(b),topic_frequency=weight*np.sqrt((a+b)/2),
                next_single=weight*np.sqrt(c))

def pairtest(frame,z):
    poscols=['item_id','pos','target'];ids=frame['feed_id'].unique()
    ps=(pl.scan_parquet(FILES).select('feed_id',*poscols).filter(pl.col('feed_id').is_in(ids.implode())).explode(*poscols).group_by('feed_id','item_id','target').agg(pl.col('pos').min()).collect())
    r=frame.with_row_index('at').join(ps,on=['feed_id','item_id','target'],validate='m:1',how='left').sort('at');assert not r['pos'].null_count()
    f,i,p,y,node,cat=[r[k].to_numpy() for k in ['q','item_id','pos','target','node','category_id']]
    st,ns=components(f);signals=scores(z);available=(z[:,4]+z[:,5])>0
    def evaluate_pairs(restrict):
        batch=[]
        for t,n in zip(st,ns):
            idx=np.arange(t,t+n);pool=idx[(node[idx]>=0)&(available[idx] if restrict else True)];yes=pool[y[pool]>0];no=pool[y[pool]==0];choice=None
            for j in yes:
                nn=no[(cat[no]==cat[j])&(node[no]!=node[j])&(i[no]!=i[j])&(np.abs(p[no]-p[j])<=5)]
                if not len(nn):continue
                at=nn[np.lexsort((i[nn],abs(p[nn]-p[j])))[0]]
                candidate=(abs(int(p[j]-p[at])),int(i[j]),int(i[at]),j,at)
                if choice is None or candidate<choice:choice=candidate
            if choice:batch.append(choice[-2:])
        a,b=np.array(batch,int).T;report={}
        for scope,ok in [('all',np.ones(len(a),bool)),('both_familiar',(z[a,2]==1)&(z[b,2]==1)),('both_new',(z[a,2]==0)&(z[b,2]==0))]:
            def plus(v):
                diff=v[a[ok]]-v[b[ok]];return float(np.mean((diff>0)+.5*(diff==0))) if len(diff) else None
            report[scope]=dict(pairs=int(ok.sum()),scores={k:plus(v) for k,v in signals.items()})
        return report
    return {k:evaluate_pairs(flag) for k,flag in [('any',False),('both_topics_covered',True)]}

def main():
    frame=pl.read_parquet(SHARED/'query.parquet');mat=np.memmap(WORK/'scores.bin',dtype='f4',mode='r',shape=(len(frame),22))
    h=(frame['wave']=='h').to_numpy();prod=pairtest(frame.filter(pl.Series(h)),mat[h]);r,fit,_,bs,_=baselines()
    q=frame.filter(pl.Series(~h));assert q.select('feed_id','item_id','target').cast(r.select('feed_id','item_id','target').schema).equals(r.select('feed_id','item_id','target'))
    keys,oldflag,newflag=release_arrays('val');assert keys.equals(q.select('feed_id','item_id'));both_periods=oldflag|newflag
    f,i,y,t=[r[k].to_numpy() for k in ['feed_id','item_id','target','timestamp']];z=mat[~h];v=scores(z);st,ns=components(f)
    prev=json.loads(RECEIPT.read_text());base=apply_release(bs['choice_release'],oldflag,newflag,f,prev['calibration'])
    compact=np.memmap(WORK/'scores-multiple-topics.bin',dtype='f4',mode='r',shape=(len(frame),22));duo=compact[~h];variant=scores(duo)
    for name in ['after_before','single_anchor','donor_window_swapped','next_topic']:
        v['two_distinct_topics_'+name]=variant[name]
    v['after_before_new_theme']=v['after_before']*(z[:,2]==0);v['after_before_old_theme']=v['after_before']*(z[:,2]==1)
    w={};pred={'frozen':base};judge=official_scorer();bins=json.loads(BINS.read_text())['bins']
    for k,values in v.items():
        pred[k],w[k]=calibration(base.astype(float),values,y,f,fit,st,ns)
    result={'production_pairs':prod,'oof_feeds':int(np.unique(f[fit]).size),'weights':w,'waves':{}}
    for name,ok in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy,zz=f[ok],i[ok],y[ok],z[ok];s,n=components(ff);old,baseline,original=gains(base[ok],ff,yy,ii);deep=(old>30)&(yy>0);oldhit=both_periods[ok];rec={}
        for k,value in pred.items():
            rank,ndcg,contrib=gains(value[ok],ff,yy,ii);diff=ndcg-baseline
            check=judge(pl.DataFrame({'feed_id':ff,'score':value[ok],'target':yy}));np.testing.assert_allclose(ndcg.mean(),check['ndcg'],atol=1e-12,rtol=0)
            first0=np.add.reduceat((yy>0)&(old==1),s)>0;first1=np.add.reduceat((yy>0)&(rank==1),s)>0
            rec[k]=dict(ndcg=float(ndcg.mean()),delta=float(diff.mean()),public_mix=float(transfer(diff,n,bins)),deep_contribution=float(np.sum((contrib-original)[deep])/len(s)),
                        deep_without_exact_id_contribution=float(np.sum((contrib-original)[deep&~oldhit])/len(s)),deep_to_top10=int((deep&(rank<=10)).sum()),deep_to_top30=int((deep&(rank<=30)).sum()),first_corrected=int((first1&~first0).sum()),first_lost=int((first0&~first1).sum()))
        np.testing.assert_allclose(rec['frozen']['ndcg'],prev['waves'][name]['choice_release']['all']['ndcg'],atol=1e-12,rtol=0)
        total=(zz[:,4]+zz[:,5])>0;own=zz[:,2]>0;stats={}
        for k,m in [('all',np.ones(len(ff),bool)),('known',own),('new',~own),('no_exact_witness',~oldhit)]:
            stats[k]=dict(candidates=int(m.sum()),positives=int(yy[m].sum()),covered_candidates=int((total&m).sum()),covered_positives=int((total&m&(yy>0)).sum()))
        result['waves'][name]=dict(feeds=len(n),participants=int((zz[s,0]>0).sum()),participants_two_different_anchor_topics=int((duo[ok][s,0]>0).sum()),mean_neighbors_two_different_topics=float(duo[ok][s,0].mean()),mean_matched_neighbor_pairs=float(zz[s,0].mean()),deep_positives=int(deep.sum()),support=stats,metrics=rec)
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n');print({w:{k:r['delta'] for k,r in v['metrics'].items()} for w,v in result['waves'].items()},flush=True)
if __name__=='__main__':main()

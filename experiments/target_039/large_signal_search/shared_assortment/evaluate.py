"""Evaluate topic response conditional on previously co-offered stock."""
import json
import numpy as np
import polars as pl
from scipy.special import softmax
from scipy.stats import rankdata
from ..choice_expert.evaluate import components,calibration,ranked_metrics,official_scorer,FIT_END,TUNE_END,BINS,transfer
from ..organic_choices.evaluate import baselines
from .stage import WORK,HERE,ID,KEY,FILES
from .offers import NEIGH


def signals(x):
    e,r,s,o=x.T
    return {'supply':np.log1p(e),'response':np.log((r+.5)/(e+.5)),
            'rotate':np.log((s+.5)/(e+.5)), 'opportunity':o>0}


def source_pairs(frame,score):
    """One exposed same-category competitor within five original positions per buyer."""
    hold=pl.read_parquet(WORK/'held.parquet')[KEY]
    pos=(pl.scan_parquet(FILES).select(KEY,ID,'pos').filter(pl.col(KEY).is_in(hold.implode()))
         .explode(ID,'pos').group_by(KEY,ID).agg(pl.col('pos').min()).collect())
    check=(frame.with_row_index('row').join(pos,on=[KEY,ID],how='left',validate='m:1').sort('row'))
    assert check['pos'].null_count()==0
    out={};a,n=components(frame['q'].to_numpy())
    pair=[];labels=frame['target'].to_numpy();cats=frame['category_id'].to_numpy();pos=check['pos'].to_numpy();ids=frame[ID].to_numpy()
    for st,nn in zip(a,n):
        sl=slice(st,st+nn); index=np.arange(st,st+nn);hit=index[(labels[sl]>0)&score['opportunity'][sl]]
        neg=index[(labels[sl]==0)&score['opportunity'][sl]]
        best=None
        for u in hit:
            comp=neg[(cats[neg]==cats[u])&(ids[neg]!=ids[u])&(np.abs(pos[neg]-pos[u])<=5)]
            if not len(comp):continue
            j=comp[np.argmin(np.abs(pos[comp]-pos[u]))]
            choice=(abs(int(pos[j])-int(pos[u])),min(int(ids[j]),int(ids[u])),u,j)
            if best is None or choice<best:best=choice
        if best:pair.append(best[-2:])
    if pair:
        h,g=np.asarray(pair).T
        for name in ['supply','response','rotate']:
            diff=score[name][h]-score[name][g]
            out[name]=float(np.mean((diff>0)+.5*(diff==0)))
    return {'pairs':len(pair),'accuracy':out}


def both_wrong(frame,base,scored):
    """Subset pre-defined by labels and two fixed earlier systems, solely for error attribution."""
    hist=pl.read_parquet('/tmp/avito-episode-return/ranking.parquet').sort(KEY,ID)
    assert hist.select([KEY,ID]).equals(frame.select([KEY,ID]).cast(hist.select([KEY,ID]).schema))
    group,hist_score,cov=[hist[k].to_numpy() for k in ('group_node','prob_real','covered')]
    y=frame['target'].to_numpy();st,sz=components(frame['feed_id'].to_numpy());ts=frame['timestamp'].to_numpy()
    out={}
    for name,keep in [('early',(ts[st]>FIT_END)&(ts[st]<=TUNE_END)),('late',ts[st]>TUNE_END)]:
        count=0;recovered={k:0 for k in scored};lost={k:0 for k in scored};corr=0
        for a,n in zip(st[keep],sz[keep]):
            sl=slice(a,a+n);c=cov[sl];lab=y[sl]
            if lab[~c].sum() or not lab[c].sum():continue
            nodes,idx=np.unique(group[sl][c],return_inverse=True)
            if len(nodes)<2:continue
            truth=np.bincount(idx,weights=lab[c]);winner=truth.argmax()
            if (truth>0).sum()!=1:continue
            own=np.empty(len(nodes));own[idx]=hist_score[sl][c];hp=own.argmax()
            def choose(s):
                return np.bincount(idx,weights=softmax(s[sl].astype(float))[c]).argmax()
            bp=choose(base)
            if bp==winner:
                corr+=1
                for k,z in scored.items():lost[k]+=int(choose(z)!=winner)
            if bp!=winner and hp!=winner:
                count+=1
                for k,z in scored.items():recovered[k]+=int(choose(z)==winner)
        out[name]={'neither_incumbent_nor_history_correct':count,'recovered_on_those':recovered,
                   'incumbent_correct_in_eligible_sample':corr,'lost_on_incumbent_correct':lost}
    return out


def main():
    query=pl.read_parquet(WORK/'query.parquet')
    x=np.fromfile(WORK/'scores.bin',np.float32).reshape(len(query),2,4)
    assert np.isfinite(x).all() and np.min(x)>=0
    h=query['wave'].to_numpy()=='h';val=query.filter(pl.Series(~h))
    raw,fit,_,bas,receipt=baselines()
    assert val.select(KEY,ID,'target').equals(raw.select(KEY,ID,'target').cast(val.select(KEY,ID,'target').schema))
    base=bas['choice_release']; f,i,y,t=[raw[k].to_numpy() for k in (KEY,ID,'target','timestamp')]
    starts,sizes=components(f);arrays={k:signals(x[~h,j,:].astype(float)) for j,k in enumerate(['multi','single'])}
    scores={'base':base};weights={}
    for src,a in arrays.items():
        for tag in ['response','rotate','supply']:
            key=src+'_'+tag
            z,w=calibration(base.astype(float),a[tag],y,f,fit,starts,sizes)
            # absent source evidence must keep the original ordering of a whole uncovered slate.
            mask=np.repeat(np.maximum.reduceat(a['opportunity'],starts),sizes)
            z[~mask]=base[~mask]
            scores[key]=z;weights[key]=w
    judge=official_scorer();bins=json.loads(BINS.read_text())['bins'];waves={}
    for w,v in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy=f[v],i[v],y[v];st,sz=components(ff);nd={};top={}
        for k,z in scores.items():
            nd[k],top[k]=ranked_metrics(z[v],ff,ii,yy)
            np.testing.assert_allclose(nd[k].mean(),judge(pl.DataFrame({'feed_id':ff,'target':yy,'score':z[v]}))['ndcg'],rtol=0,atol=1e-12)
        np.testing.assert_allclose(nd['base'].mean(),receipt['waves'][w]['metrics']['add_personal_vs_intrinsic']['ndcg'],atol=1e-12,rtol=0)
        def comparison(k,j):
            d=nd[k]-nd[j]
            return {'delta':d.mean(),'public_mix':transfer(d,sz,bins),'better':int((d>1e-12).sum()),'worse':int((d< -1e-12).sum()),
                    'first_fixed':int(((yy[top[k]]>0)&(yy[top[j]]==0)).sum()),'first_lost':int(((yy[top[j]]>0)&(yy[top[k]]==0)).sum())}
        cmp={k:comparison(k,'base') for k in scores if k!='base'}
        cmp.update({f'multi_response_vs_{j}':comparison('multi_response',j) for j in ('multi_rotate','single_response','multi_supply')})
        covered=arrays['multi']['opportunity'][v]
        waves[w]=dict(feeds=len(st),ndcg={k:z.mean() for k,z in nd.items()},comparisons=cmp,
                      feeds_with_multi_evidence=int((np.maximum.reduceat(covered,st)).sum()),
                      covered_candidates=int(covered.sum()),candidates=len(yy),covered_positives=int(yy[covered].sum()),all_positives=int(yy.sum()))
    result=dict(weights=weights,waves=waves,ordinary=source_pairs(query.filter(pl.Series(h)),signals(x[h,0,:].astype(float))),
                difficult_topics=both_wrong(raw,base,{k:scores[k] for k in ('multi_response','multi_rotate','single_response','multi_supply')}))
    (HERE/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['ordinary'],result['difficult_topics'],flush=True)
    for w,d in waves.items():print(w,{k:round(z['delta'],6) for k,z in d['comparisons'].items()},flush=True)


if __name__=='__main__':main()

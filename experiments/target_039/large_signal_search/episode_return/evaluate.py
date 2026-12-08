"""Predefined evaluation of episode-ending information conditional on frequency and recency."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from experiments.neural_fulltrain_20261117.compare import digest
from experiments.target_039.group_error_budget.oracle_exact import best_group_dcg
from ..choice_expert.evaluate import BINS,FIT_END,TUNE_END,components,calibration,ranked_metrics,official_scorer,transfer
from ..organic_choices.evaluate import baselines

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-episode-return')
INPUTS=('base','real','rotate')
PRIMARY=('real_residual','rotate_residual')


def load(path,official):
    keys=['feed_id','item_id']
    d=pl.read_parquet(path).sort(keys)
    expected=set(keys+['covered']+['prob_'+k for k in INPUTS])
    if not expected<=set(d.columns) or 'target' in d.columns:raise ValueError("Prediction file must contain the three log odds, coverage, and keys; targets come solely from the official validation set")
    if len(d)!=len(official) or not d.select(keys).cast(official.select(keys).schema).equals(official.select(keys)):
        raise ValueError("Candidate roster differs from official validation")
    assert d['covered'].dtype==pl.Boolean and d['covered'].null_count()==0
    covered=d['covered'].to_numpy()
    logit={k:d['prob_'+k].cast(pl.Float64).to_numpy() for k in INPUTS}
    for x in logit.values():assert np.isfinite(x).all() and np.all(x[~covered]==0)
    logit['real_residual']=logit['real']-logit['base']
    logit['rotate_residual']=logit['rotate']-logit['base']
    groups=None
    if 'group_node' in d.columns:
        assert d.filter(pl.col('covered'))['group_node'].null_count()==0
        groups=d['group_node'].fill_null(-1).cast(pl.Int64).to_numpy()
    return covered,groups,logit


def ceilings(baseline,items,labels,group,covered,signals,starts,sizes):
    # A fixed score for each covered topic plus a positive multiple of baseline keeps each within-topic order.
    # All uncovered items share one score correction (zero) and retain their original order as a single chain.
    # The exact DP additionally allows arbitrary interleavings of these chains, making it an upper bound.
    exact=np.empty(len(sizes));feasible=np.empty(len(sizes));reference=np.empty(len(sizes))
    constant={k:True for k in signals}
    for j,(s,n) in enumerate(zip(starts,sizes,strict=True)):
        sl=slice(s,s+n)
        order=np.lexsort((items[sl],labels[sl],-baseline[sl]))
        lab=labels[sl][order].astype(int);cov=covered[sl][order]
        codes=np.unique(group[sl][order],return_inverse=True)[1]
        codes=np.where(cov,codes+1,0)
        discount=1/np.log2(np.arange(n)+2.)
        ideal=discount[:lab.sum()].sum()
        if not ideal:
            reference[j]=feasible[j]=exact[j]=1.
            continue
        opt=base=lab@discount
        # A feasible member of the model class pushes one covered topic to the top or to the bottom.
        for node in np.unique(codes[cov]):
            take=codes==node
            for k,score in signals.items():
                if constant[k] and np.ptp(score[sl][order][take])>1e-6:constant[k]=False
            inside=lab[take];outside=lab[~take];m=len(inside)
            opt=max(opt,inside@discount[:m]+outside@discount[m:],
                        outside@discount[:n-m]+inside@discount[n-m:])
        bound=best_group_dcg(codes,lab,discount)
        if base>opt+1e-9 or opt>bound+1e-9:raise ValueError("Oracle order is inconsistent")
        reference[j]=base/ideal;feasible[j]=opt/ideal;exact[j]=bound/ideal
    return reference,feasible,exact,constant


def run(path,outfile):
    raw,fit,_,bas,receipt=baselines()
    y,f,i,t=[raw[k].to_numpy() for k in ('target','feed_id','item_id','timestamp')]
    st,sz=components(f);covered,groups,signals=load(path,raw)
    base=bas['choice_release'];scores={'release':base};weights={}
    for name,value in signals.items():scores[name],weights[name]=calibration(base.astype(float),value,y,f,fit,st,sz)
    bins=json.loads(BINS.read_text())['bins'];judge=official_scorer()
    out={'fit_feeds':int(np.unique(f[fit]).size),'fit_rows':int(fit.sum()),'input_sha256':digest(path),
         'evaluator_sha256':digest(HERE/'evaluate.py'),'oof_coefficients':weights,'waves':{}}
    for wave,sel in (('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END),('pooled',t>FIT_END)):
        yy,ff,ii=y[sel],f[sel],i[sel]
        starts,sizes=components(ff);assert len(starts)=={'early':2069,'late':4811,'pooled':6880}[wave]
        nd={};top={}
        for k,s in scores.items():
            vals=s[sel]
            nd[k],top[k]=ranked_metrics(vals,ff,ii,yy)
            if wave!='pooled':
                measured=judge(pl.DataFrame({'feed_id':ff,'target':yy,'score':vals.astype('f4')}))
                assert measured['groups']==len(sizes) and measured['independent_numpy_check']=='passed'
                np.testing.assert_allclose(nd[k].mean(),measured['ndcg'],rtol=0,atol=1e-12)
        np.testing.assert_allclose(nd['release'].mean(),receipt['waves'][wave]['metrics']['add_personal_vs_intrinsic']['ndcg'],rtol=0,atol=1e-12)
        def compare(a,b):
            z=nd[a]-nd[b]
            return {'delta_full_ndcg':float(z.mean()),'delta_public_length_weights':transfer(z,sizes,bins),
                    'feeds_helped':int((z>1e-12).sum()),'feeds_harmed':int((z< -1e-12).sum()),
                    'top1_fixed':int(((yy[top[a]]>0)&(yy[top[b]]==0)).sum()),
                    'top1_lost':int(((yy[top[b]]>0)&(yy[top[a]]==0)).sum())}
        cmp={k+'_vs_release':compare(k,'release') for k in signals}
        for a,b in (('real_residual','rotate_residual'),('real','rotate'),('real','base'),('rotate','base')):
            cmp[a+'_vs_'+b]=compare(a,b)
        cov=covered[sel];c=np.add.reduceat(cov.astype(int),starts);yc=np.add.reduceat((cov&yy.astype(bool)).astype(int),starts)
        wave_signals={k:v[sel] for k,v in signals.items()}
        obj={'feeds':len(sizes),'candidate_rows':len(yy),'covered_feeds':int((c>0).sum()),'covered_candidates':int(c.sum()),
             'feeds_with_covered_positive':int((yc>0).sum()),'covered_positives':int(yc.sum()),'positives':int(yy.sum()),
             'ndcg':{k:float(v.mean()) for k,v in nd.items()},'comparisons':cmp}
        if groups is not None:
            br,feasible,upper,constant=ceilings(base[sel],ii,yy,groups[sel],cov,wave_signals,starts,sizes)
            np.testing.assert_allclose(br,nd['release'],rtol=0,atol=1e-12)
            obj['oracle']={'uses_validation_labels':True,'each_signal_constant_within_covered_group':constant,
                 'scope':'uncovered candidates form one unchanged internal ordering; covered items retain their choice-release order within each group',
                 'feasible_one_group_top_or_bottom':{'delta_full_ndcg':float((feasible-br).mean()),'delta_public_length_weights':transfer(feasible-br,sizes,bins)},
                 'unrestricted_group_interleaving_upper_bound':{'delta_full_ndcg':float((upper-br).mean()),'delta_public_length_weights':transfer(upper-br,sizes,bins),
                      'feeds_with_possible_gain':int((upper>br+1e-12).sum())}}
            for k,isconstant in constant.items():
                if isconstant and np.max(nd[k]-upper)>1e-7:raise ValueError('Group-only scores exceeded upper bound')
        out['waves'][wave]=obj
        print(wave,{k:round(cmp[k]['delta_full_ndcg'],7) for k in ('real_residual_vs_release','rotate_residual_vs_release','real_residual_vs_rotate_residual','real_vs_release')},flush=True)
    outfile.write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=WORK/'ranking.parquet')
    p.add_argument('--output',type=Path,default=HERE/'results.json');a=p.parse_args();run(a.input,a.output)

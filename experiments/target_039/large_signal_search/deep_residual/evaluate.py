"""Evaluate frozen whole-slate scores and count every displaced positive."""
import json
import numpy as np
import polars as pl

from .data import WORK,HERE
from .train import ARMS
from ..choice_expert.evaluate import BINS,FIT_END,TUNE_END,components,ranked_metrics,official_scorer,transfer
from ..organic_choices.evaluate import RELEASE
from experiments.neural_fulltrain_20261117.compare import digest


def judged_ranks(s,feed,item,target):
    st,n=components(feed)
    order=np.lexsort((item,target,-s.astype('f4'),feed))
    ranks=np.empty(len(feed),'i4')
    ranks[order]=np.arange(len(feed))-np.repeat(st,n)+1
    return ranks


def metrics(f,i,y,base,gate,models,bins,official=True):
    st,n=components(f);judge=official_scorer()
    disc=1./np.log2(np.arange(n.max())+2.)
    idcg=np.r_[0,np.cumsum(disc)][np.add.reduceat(y,st).astype(int)]
    owner=np.repeat(np.arange(len(st)),n)
    assert idcg.min()>0
    c=np.add.reduceat(gate.astype(int),st);pp=np.add.reduceat((gate&(y>0)).astype(int),st)
    counters={};rr={};nd={}
    for k,s in {'release':base,**models}.items():
        r=judged_ranks(s,f,i,y);v,top=ranked_metrics(s,f,i,y)
        contrib=y*disc[r-1]/idcg[owner]
        np.testing.assert_allclose(v,np.add.reduceat(contrib,st),atol=1e-12,rtol=0)
        if official:
            score=judge(pl.DataFrame({'feed_id':f,'score':s,'target':y}))
            np.testing.assert_allclose(v.mean(),score['ndcg'],atol=1e-12,rtol=0)
        rr[k]=r;nd[k]=v
        # Conditional true-positive retrieval if forced to choose among the same consensus-tail candidates.
        idx=np.flatnonzero(gate)
        selected=idx[np.lexsort((i[idx],y[idx],-s[idx],f[idx]))]
        g0=np.r_[0,np.flatnonzero(np.diff(f[selected]))+1]
        selected_top=selected[g0]
        ok=pp[c>0]>0
        counters[k]={'ndcg':float(v.mean()),'top1_positives':int(y[top].sum()),
                     'deep_positives_in_top10':int(np.sum(gate&(y>0)&(r<=10))),
                     'deep_positives_in_top30':int(np.sum(gate&(y>0)&(r<=30))),
                     'positive_first_within_deep_given_positive':int(y[selected_top[ok]].sum())}
    def compare(k,other):
        x,w=rr[k],rr[other];d=nd[k]-nd[other]
        delta=y*(disc[x-1]-disc[w-1])/idcg[owner]
        decomp={('permitted' if group else 'others'):float(np.sum(delta[gate==group])/len(st)) for group in (True,False)}
        np.testing.assert_allclose(sum(decomp.values()),d.mean(),atol=1e-12,rtol=0)
        def boundary(depth):
            added=(x<=depth)&(w>depth);lost=(x>depth)&(w<=depth)
            return {'new_entries':int(added.sum()),'positive_entries':int(y[added].sum()),'positive_displaced':int(y[lost].sum())}
        return {'delta_ndcg':float(d.mean()),'delta_public_length_weights':transfer(d,n,bins),'helped':int((d>1e-12).sum()),
                'harmed':int((d< -1e-12).sum()),'unchanged':int((np.abs(d)<=1e-12).sum()),'by_original_support':decomp,
                'cross_1':boundary(1),'cross_10':boundary(10),'cross_30':boundary(30)}
    comp={k+'_vs_release':compare(k,'release') for k in models}
    for k in ('ordinary','without_geometry','gate'):comp['specialist_vs_'+k]=compare('specialist',k)
    return {'feeds':len(n),'rows':len(f),'eligible_feeds':int((c>0).sum()),'candidate_dark':int(c.sum()),
            'positives':int(y.sum()),'dark_positive':int(pp.sum()),'feeds_with_true_dark_positive':int((pp>0).sum()),
            'metrics':counters,'comparisons':comp}


def main():
    with np.load(WORK/'context.npz') as p:d={k:p[k] for k in p.files}
    gate=pl.read_parquet(WORK/'consensus.parquet',columns=['support'])['support'].to_numpy()
    with np.load(WORK/'outputs.npz') as p:outputs={k:p[k] for k in p.files}
    train=json.loads((HERE/'training.json').read_text())
    bins=json.loads(BINS.read_text())['bins']
    receipt=json.loads((RELEASE/'equal-42-666.json').read_text())
    out={'frozen_before_waves_protocol_sha256':digest(HERE/'protocol.md'),'geometry_sha256':digest(WORK/'geometry.parquet'),
         'source_consensus_sha256':digest(WORK/'consensus.parquet'),'model_weights':train['weights'],'waves':{}}
    t=d['ts']
    for name,keep in [('inner_calibration',d['cal']),('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END),('pooled',t>FIT_END)]:
        f,item,y,anchor=(d[k][keep] for k in ('feed','item','target','anchor'))
        mask=gate[keep];scores={}
        for k in [*ARMS,'gate']:
            raw=outputs[('nested_' if name=='inner_calibration' and k!='gate' else '')+k][keep]
            w=train['weights'][k];s=anchor.copy()
            s[mask]=anchor[mask].astype(float)+w['offset']+w['slope']*(raw[mask]-w['mean'])/w['scale']
            assert np.array_equal(s[~mask],anchor[~mask])
            scores[k]=s
        # Best ranking with immutable positions relative to one another for all unscored candidates.
        oracle=anchor.copy()
        oracle[mask&(y>0)]=1000.;oracle[mask&(y==0)]=-1000.
        scores['oracle']=oracle
        result=metrics(f,item,y,anchor,mask,scores,bins,official=name!='pooled')
        if name!='inner_calibration':
            known=receipt['waves'][name]['metrics']['add_personal_vs_intrinsic']['ndcg']
            np.testing.assert_allclose(result['metrics']['release']['ndcg'],known,atol=1e-12,rtol=0)
        out['waves'][name]=result
        print(name,result['candidate_dark'],result['dark_positive'],{k:round(z['delta_ndcg'],6) for k,z in result['comparisons'].items()},flush=True)
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':main()

"""Score the prespecified demand/co-display likelihood features and matched controls on complete feeds."""
import json

import numpy as np
import polars as pl

from .bank import HERE, WORK, QUERY, read, query
from ...sequential_transducer.context_readout.fit import make_baseline
from ...supervised_item_identity.trajectory_choice.intent_filter.fit import target_fit
from ...target_guided_updates.evaluate import FIT_END, TUNE_END, assess, compare, components, official_scorer

ARMS = {
    'demand': [0,1], 'display':[2,3], 'display_sham':[4,5],
    'marginal':[0,1,2,3], 'marginal_sham':[0,1,4,5],
    'paired':[0,1,2,3,6,7], 'paired_sham':[0,1,2,3,8,9],
}


def main():
    data,baseline,old,_=make_baseline();f,i,t,y,cal=(data[k] for k in ('f','i','t','y','prior'))
    features=read('features');ids=query('query_item');terms=query('terms');qoff=query('query_off');starts,n=components(f)
    np.testing.assert_array_equal(np.r_[starts,len(i)],qoff)
    reconstructed=np.zeros_like(i);mask=ids>=0;reconstructed[mask]=terms[ids[mask]];np.testing.assert_array_equal(i,reconstructed)
    check=pl.read_parquet(QUERY/'witness.parquet',columns=['feed_id','item_id']);np.testing.assert_array_equal(check['feed_id'],f);np.testing.assert_array_equal(check['item_id'],i)
    assert len(features)==len(i) and len(np.unique(f[old]))==5006
    frozen={};prediction={'incumbent':baseline}
    for name,cols in ARMS.items():
        x=features[:,cols].T.copy().T.astype('f8');w=target_fit(x[old],baseline[old].astype('f8'),y[old],f[old]);frozen[name]=w.tolist();prediction[name]=(baseline.astype('f8')+x@w).astype('f4')
    freeze={'older_fit_feeds':int(len(np.unique(f[old]))),'fields':ARMS,'fixed_weights':frozen,'older_min_time':int(t[old].min()),'older_max_time':int(t[old].max())}
    (HERE/'frozen.json').write_text(json.dumps(freeze,indent=2)+'\n')
    judge=official_scorer();out={}
    for tag,m in [('calibration',cal),('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        assert t[m].min()>t[old].max()
        ff=f[m];ii=i[m];yy=y[m];z=features[m];st,sz=components(ff)
        def coverage(g):
            return dict(rows=int(g.sum()), row_share=float(g.mean()), feeds=int(np.maximum.reduceat(g,st).sum()), positives=int(yy[g].sum()),
                        positive_share=float(yy[g].sum()/yy.sum()))
        obs={k:assess(s[m],ff,ii,yy,judge) for k,s in prediction.items()}
        comps={}
        for name,base in [('paired','incumbent'),('demand','incumbent'),('display','incumbent'),('display_sham','incumbent'),('marginal','incumbent'),('marginal','demand'),('marginal','marginal_sham'),('paired','marginal'),('paired','paired_sham'),('display','display_sham')]:
            comps[name+'_vs_'+base]=compare(obs[name],obs[base],yy)
        out[tag]=dict(feeds=len(st),rows=len(ii), positives=int(yy.sum()), coverage={k:coverage(g) for k,g in {'demand':z[:,0]>0,'display':z[:,2]>0,'display_only':(z[:,2]>0)&(z[:,0]==0),'demand_only':(z[:,0]>0)&(z[:,2]==0),'demand_and_display_on_same_exact_pair':z[:,10]>0,'display_sham':z[:,4]>0}.items()},
            ndcg={k:float(v['ndcg'].mean()) for k,v in obs.items()}, comparisons=comps)
        print(tag,'ndcg',out[tag]['ndcg'],'coverage',out[tag]['coverage']['display_only'],flush=True)
    receipt=dict(source_bank=json.loads((HERE/'bank.json').read_text()), source_query=json.loads((HERE/'query.json').read_text()), protocol='protocol.md', fit='frozen.json', folds=out)
    tmp=HERE/'results.partial.json';tmp.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n');tmp.replace(HERE/'results.json')

if __name__=='__main__':main()

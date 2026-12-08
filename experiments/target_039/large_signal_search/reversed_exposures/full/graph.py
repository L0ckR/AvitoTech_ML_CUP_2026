"""Transfer quality inferred from wins in both orderings to a single recurring listing against new rivals."""
import json
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit
from .data import HERE,WORK
from ...organic_choices.evaluate import baselines
from ...choice_expert.evaluate import components,calibration,ranked_metrics,official_scorer,FIT_END,TUNE_END


def node_quality(a,b,winner,train):
    ids=np.unique(np.r_[a[train],b[train]])
    i,j=np.searchsorted(ids,a[train]),np.searchsorted(ids,b[train]);wins=winner[train]
    def loss(w):
        score=w[i]-w[j];err=2*expit(score)-wins
        return np.sum(2*np.logaddexp(0,score)-wins*score)+w@w, np.bincount(i,err,len(ids))-np.bincount(j,err,len(ids))+2*w
    opt=minimize(loss,np.zeros(len(ids)),jac=True,method='L-BFGS-B',options={'ftol':1e-11})
    assert opt.success
    return ids,opt.x


def get(ids,w,item):
    idx=np.searchsorted(ids,item).clip(0,len(ids)-1); known=ids[idx]==item
    return np.where(known,w[idx],0.),known


def main():
    panel=pl.read_parquet(WORK/'support.parquet').sort('held','key','flip').filter(pl.col('supported'))
    rows=panel.filter(pl.col('flip')==0);key=rows['key'].to_numpy()
    a,b=(key>>np.uint64(32)).astype('i8'),(key%np.uint64(2**32)).astype('i8')
    outcome=panel['a_won'].to_numpy().reshape(-1,2).sum(1);tr=~rows['held'].to_numpy()
    gap=np.log((3.+panel['bottom_pos'].to_numpy())/(3.+panel['top_pos'].to_numpy())).reshape(-1,2).mean(1)
    cats=rows['category_id'].to_numpy().astype(int);strata=cats*4+np.digitize(gap,[.3,1.])
    rnd=np.random.default_rng(74);permuted=outcome.copy()
    for z in np.unique(strata[tr]):
        k=np.flatnonzero(tr&(strata==z));permuted[k]=outcome[rnd.permutation(k)]
    src,fit,_,score,_=baselines()
    item,feed,t,y=(src[k].to_numpy() for k in ['item_id','feed_id','timestamp','target']);st,sz=components(feed)
    base=score['choice_release'].astype(float);arms={'release':base};check={};cal={}
    for arm,v in [('real',outcome),('shuffled',permuted)]:
        ids,w=node_quality(a,b,v,tr);z1,ka=get(ids,w,a);z2,kb=get(ids,w,b)
        zz=z1-z2;hh=~tr&(ka|kb)
        check[arm]={'items':len(ids),'held_supported_pairs_with_prior_item':int(hh.sum()),'held_total':int((~tr).sum()),
                    'held_pair_logloss':float((2*np.logaddexp(0,zz[hh])-outcome[hh]*zz[hh]).mean()/2)}
        source,known=get(ids,w,item)
        arms[arm],cal[arm]=calibration(base,source,y,feed,fit,st,sz)
    judge=official_scorer();out={'weights':cal,'source':check,'waves':{}}
    for tag,mask in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff=feed[mask];ii=item[mask];yy=y[mask];kk=known[mask];ns=components(ff)[0]
        z={'candidate_id_coverage':float(kk.mean()),'feeds_with_known_item':int(np.maximum.reduceat(kk,ns).sum()),
           'covered_positives':int((kk&yy.astype(bool)).sum()),'metrics':{}};nd={}
        for k,v in arms.items():
            scores=v[mask].astype('f4');nd[k],top=ranked_metrics(scores,ff,ii,yy)
            official=judge(pl.DataFrame({'feed_id':ff,'target':yy,'score':scores}))
            np.testing.assert_allclose(official['ndcg'],nd[k].mean(),atol=1e-12,rtol=0)
            z['metrics'][k]=float(nd[k].mean())
        for k in ['release','shuffled']:z['real_minus_'+k]=float((nd['real']-nd[k]).mean())
        out['waves'][tag]=z
    (HERE/'individual_id.json').write_text(json.dumps(out,indent=2)+'\n');print(out,flush=True)


if __name__=='__main__':main()

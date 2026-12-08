"""Label-free upper bound on the possible leaderboard change of a fixed submission."""
import itertools
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize_scalar
from .official import judge
from ....sequential_transducer.data import Shard, parts

HERE=Path(__file__).resolve().parent
CUTOFF=1790497920


def discounts(score):
    """Lower/upper positive-item discounts valid for the published pessimistic tie rule."""
    order=np.argsort(-score,axis=1,kind="stable")
    inverse=np.argsort(order,axis=1)
    sorted_score=np.take_along_axis(score,order,axis=1)
    slot=np.arange(1,score.shape[1]+1)[None,:]
    change=sorted_score[:,1:]!=sorted_score[:,:-1]
    first=np.maximum.accumulate(np.where(np.pad(change,((0,0),(1,0)),constant_values=True),slot,1),axis=1)
    last=np.minimum.accumulate(np.where(np.pad(change,((0,0),(0,1)),constant_values=True),slot,score.shape[1])[:,::-1],axis=1)[:,::-1]
    disc=1/np.log2(np.arange(score.shape[1])+2.)
    return (disc[np.take_along_axis(last,inverse,axis=1)-1],
            disc[np.take_along_axis(first,inverse,axis=1)-1])


def envelope(old_low,new_high,mu):
    # max_y (NDCG_new - (1+mu)*NDCG_old); k positives select the k largest differences.
    n=old_low.shape[1]
    idcg=np.cumsum(1/np.log2(np.arange(n)+2.))
    change=new_high-(1+mu)*old_low
    q=np.sort(change,axis=1)[:,::-1].cumsum(1)/idcg
    return np.maximum(q.max(1),-mu)


def audit():
    # Exhaustive binary grades and three independent tie structures.
    s0=np.array([[0.,3.,3.,1.,1.,0.],[0.,1.,2.,3.,4.,5.]])
    s1=np.array([[1.,1.,0.,3.,2.,0.],[1.,2.,3.,4.,5.,0.]])
    low,_=discounts(s0);_,hi=discounts(s1)
    for mu in (-.7,0,.2):
        expected=np.full(2,-np.inf)
        for y in itertools.product((0,1),repeat=6):
            y=np.asarray(y);D=1/np.log2(np.arange(6)+2.)
            def nd(s):
                if y.sum()==0: return 1.
                return float(y[np.lexsort((y,-s))]@D/D[:y.sum()].sum())
            expected=np.maximum(expected,[nd(b)-(1+mu)*nd(a) for a,b in zip(s0,s1)])
        result=envelope(low,hi,mu)
        assert (result>=expected-1e-12).all() and abs(result[1]-expected[1])<1e-12


def main():
    audit()
    new_path=HERE/"submission-joint-crossed-numeric-older-calibration.parquet"
    public=json.loads((judge.PUBLIC_DIR/"public-result.json").read_text())
    base_pub=float(public["public_ndcg"])
    base=pl.read_parquet(judge.INCUMBENT).sort(judge.KEYS)
    submitted=pl.read_parquet(new_path).sort(judge.KEYS)
    assert base.select(judge.KEYS).equals(submitted.select(judge.KEYS))
    meta=[]
    for k in parts("test"):
        s=Shard("test",k)
        meta.append(pl.DataFrame(dict(feed_id=s.feed,time=s.timestamp,size=s.size)))
    meta=pl.concat(meta).sort("feed_id")
    f,n,t=(meta[k].to_numpy() for k in ("feed_id","size","time"))
    assert np.array_equal(np.repeat(f,n),base["feed_id"].to_numpy())
    use=t<=CUTOFF;count=int(use.sum())
    assert count==8580
    offset=np.r_[0,n.cumsum()[:-1]]
    b=base["score"].to_numpy();v=submitted["score"].to_numpy()
    blocks=[]; tied=0; top_changed=0; changed=0
    for length in np.unique(n[use]):
        rows=offset[use&(n==length),None]+np.arange(length)[None,:]
        a,c=b[rows],v[rows]
        low,_=discounts(a);_,high=discounts(c)
        blocks.append((low,high))
        tied+=int(np.sum((np.diff(np.sort(a),axis=1)==0).any(1)|(np.diff(np.sort(c),axis=1)==0).any(1)))
        top_changed+=int((a.argmax(1)!=c.argmax(1)).sum())
        changed+=int((np.argsort(a,kind="stable")!=np.argsort(c,kind="stable")).any(1).sum())
    def bound(mu):
        assert mu>=-1.
        return float(mu*base_pub+sum(envelope(a,c,mu).sum() for a,c in blocks)/count)
    cap=bound(0.)
    opt=minimize_scalar(bound,bounds=(-.5,.5),method="bounded",options=dict(xatol=1e-5))
    assert opt.success
    best_mu=min([0.,float(opt.x)],key=bound)
    val=bound(best_mu)
    report=dict(feed_count=count,rows=int(n[use].sum()),cutoff=CUTOFF,public_base=base_pub,
         changed_feeds=changed,changed_leaders=top_changed,feeds_with_ties_either=tied,
         any_labels_upper_delta=cap,upper_delta_at_reported_public_base=val,
         upper_public_at_reported_base=base_pub+val,dual_multiplier=best_mu,
         minimum_share_of_upper_delta_for_039=float((.39-base_pub)/val),
         base_file_sha256=judge.digest(judge.INCUMBENT),submission_sha256=judge.digest(new_path))
    judge.save(HERE/"test-capacity.json",report)
    print(report,flush=True)


if __name__=="__main__":main()

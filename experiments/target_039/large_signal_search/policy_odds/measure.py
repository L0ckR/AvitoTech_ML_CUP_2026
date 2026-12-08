"""Contrast domain-density log odds separately among positives and uniform intrafeed negatives."""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from ..choice_expert.evaluate import FIT_END, TUNE_END, components, official_scorer, ranked_metrics
from ..cross_category_audience.evaluate import combine
from ..exact_covisits.recent.release import HERE as COV, arrays, apply
from ..organic_choices.evaluate import baselines
from ..witness_choice.learn import STATIC, WORK as SOURCE

HERE = Path(__file__).resolve().parent


def make_sample(table, eligible, seed):
    # Uniform permutation within grouping followed by a cap gives uniform distinct IDs.
    frame = table.select("q","item_id","target").with_row_index("row")
    frame = frame.filter(pl.Series(eligible)).with_columns(pl.col("target").n_unique().over("q","item_id").alias("labels"))
    frame = frame.filter(pl.col("labels")==1).unique(["q","item_id"], keep="first", maintain_order=True)
    rng = np.random.default_rng(seed)
    frame = frame.with_columns(pl.Series("lot", rng.random(len(frame)))).sort("q","target","lot")
    frame = frame.with_columns((pl.col("row").cum_count().over("q","target")-1).alias("ix"))
    frame = (frame.filter(pl.col("ix") < pl.when(pl.col("target")==1).then(1).otherwise(4))
             .filter(pl.col("target").n_unique().over("q")==2).sort("q","row"))
    sample = frame["row"].to_numpy()
    q = frame["q"].to_numpy()
    s,n = components(q)
    shuffled = np.zeros(len(q),bool)
    shuffled[s+(rng.random(len(n))*n).astype(int)]=True
    return sample, frame["target"].to_numpy().astype(bool), shuffled, np.repeat(1/(n-1),n)


def inputs(table, ids):
    geo = table.select(STATIC).to_numpy().astype("f4")
    q = table["q"].to_numpy()
    st,n = components(q)
    assert np.array_equal(q[st],np.arange(len(st)))
    aggregate = [np.log1p(n)]
    for k in (1,2,3,4,5,6):
        col = geo[:,k]
        valid=np.isfinite(col); num=np.maximum(1,np.add.reduceat(valid.astype("i4"),st))
        finite=np.where(valid,col,0).astype(float)
        mu=np.add.reduceat(finite,st)/num
        sd=np.maximum(0,np.add.reduceat(finite**2,st)/num-mu**2)**.5
        aggregate.extend((mu,sd))
    return np.column_stack((geo[ids],np.column_stack(aggregate)[q[ids]])).astype("f4")


def classifier(a, b, wa, wb):
    x=np.concatenate((a,b)); y=np.r_[np.zeros(len(a),"i1"),np.ones(len(b),"i1")]
    w=np.r_[wa/wa.sum(),wb/wb.sum()]*(len(x)/2)
    train=lgb.Dataset(x,label=y,weight=w,categorical_feature=[0])
    args=dict(objective="binary",learning_rate=.07,num_leaves=12,max_depth=4,min_data_in_leaf=150,
              num_threads=2,verbosity=-1,deterministic=True,force_col_wise=True,lambda_l2=12.)
    return lgb.train(args,train,num_boost_round=75)


def main():
    p=pl.read_parquet(SOURCE/"production/rows.parquet")
    v=pl.read_parquet(SOURCE/"val/rows.parquet")
    raw,allowed,_,archive,_=baselines()
    keys=["feed_id","item_id","target"]
    assert raw.select(keys).equals(v.select(keys).cast(raw.select(keys).schema))
    f,i,t,y,u=[raw[c].to_numpy() for c in ("feed_id","item_id","timestamp","target","user_id")]
    st,n=components(f);cut=np.quantile(t[st][allowed[st]],2/3)
    cal=allowed&(t>cut)
    learn=allowed&(t<=cut)&~np.isin(u,np.unique(u[cal&(u>0)]))
    assert p["timestamp"].max() < t.min()
    a,ap,ash,aw=make_sample(p,np.ones(len(p),bool),534971)
    b,bp,bsh,bw=make_sample(v,learn,835920)
    X=inputs(p,a);Z=inputs(v,np.arange(len(v)));T=Z[b]
    def predict(model):
        return model.predict(Z,raw_score=True,num_threads=2).astype("f4")
    def conditional(source_wins,train_wins):
        pos=classifier(X[source_wins],T[train_wins],np.ones(source_wins.sum()),np.ones(train_wins.sum()))
        neg=classifier(X[~source_wins],T[~train_wins],aw[~source_wins],bw[~train_wins])
        return predict(pos)-predict(neg)
    signals=dict(conditional=conditional(ap,bp),permuted=conditional(ash,bsh),
        pooled=predict(classifier(X,T,np.where(ap,1.,aw),np.where(bp,1.,bw))),
        target_choice=predict(classifier(T[~bp],T[bp],bw[~bp],np.ones(bp.sum()))))
    indices,old,recent=arrays("val")
    assert indices.cast(raw.select(keys[:2]).schema).equals(raw.select(keys[:2]))
    receipt=json.loads((COV/"submission.json").read_text())
    base=apply(archive["choice_release"],old,recent,f,receipt["calibration"])
    scores={"base":base};weights={}
    for name,z in signals.items():
        scores[name],weights[name]=combine(base.astype(float),[z],y,cal,f)
    metrics={}
    for label,mask in (("early",(t>FIT_END)&(t<=TUNE_END)),("late",t>TUNE_END)):
        ff,ii,yy=f[mask],i[mask],y[mask]
        baseline,top0=ranked_metrics(base[mask],ff,ii,yy)
        np.testing.assert_allclose(baseline.mean(),receipt["waves"][label]["choice_release"]["all"]["ndcg"],atol=1e-12,rtol=0)
        out={}
        for name,s in scores.items():
            val=s[mask];nd,top=ranked_metrics(val,ff,ii,yy)
            np.testing.assert_allclose(nd.mean(),official_scorer()(pl.DataFrame(dict(feed_id=ff,target=yy,score=val)))["ndcg"],atol=1e-12,rtol=0)
            out[name]=dict(ndcg=float(nd.mean()),delta=float((nd-baseline).mean()),first_fixed=int(((yy[top]>0)&(yy[top0]==0)).sum()),
                           first_lost=int(((yy[top]==0)&(yy[top0]>0)).sum()))
        metrics[label]=out
    result=dict(previous_feeds=p["q"].n_unique(),source_positive=int(ap.sum()),source_negative=int((~ap).sum()),
                randomized_fit_feeds=int(bp.sum()),randomized_fit_negatives=int((~bp).sum()),calibration_feeds=int(np.unique(f[cal]).size),
                weights=weights,waves=metrics)
    (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print({w:{k:v["delta"] for k,v in z.items()} for w,z in metrics.items()},flush=True)


if __name__=="__main__":
    main()

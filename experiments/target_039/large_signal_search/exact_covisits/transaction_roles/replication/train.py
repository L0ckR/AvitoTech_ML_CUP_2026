"""Train on future exact links; test link replication, then actual ranking with frozen scores."""
import json
import numpy as np
from catboost import CatBoostClassifier
from scipy.special import expit
from scipy.stats import rankdata

from .stage import HERE,WORK,a
from ...recent.evaluate import arrays
from ....sequential_transducer.context_readout.fit import make_baseline
from ....supervised_item_identity.trajectory_choice.intent_filter.fit import target_fit
from ....target_guided_updates.evaluate import assess,compare,components,official_scorer,per_feed_ndcg,FIT_END,TUNE_END,sup

DOSES=(0.,.25,.5,1.)
INPUTS={"degree":[0,1,2,3,4,8,9],"real":[0,1,2,3,4,8,9,10,11,12,13],"sham":[0,1,2,3,4,8,9,14,15,16,17]}


def model():
    return CatBoostClassifier(iterations=260,depth=5,learning_rate=.055,l2_leaf_reg=5,
                              verbose=False,thread_count=3,random_seed=18239,allow_writing_files=False)


def forecasts(x,mask,response,fit,feed,fold,arm):
    inputs=np.log1p(x[:,INPUTS[arm]])
    weight=np.zeros(len(x),"f4")
    valid_rows=np.flatnonzero(mask)
    _,sz=components(feed[valid_rows])
    weight[valid_rows]=np.repeat(1/sz,sz)
    oof=np.zeros(len(x),"f4")
    for k in (-1,0,1,2):
        train=mask & fit
        test=mask & ~fit
        if k>=0:
            train=train & (fold!=k)
            test=mask & fit & (fold==k)
        rows=np.flatnonzero(train)
        learner=model()
        w=weight[rows]
        learner.fit(inputs[rows],response[rows],sample_weight=w/w.mean())
        oof[test]=learner.predict_proba(inputs[test])[:,1]
        if k==-1:
            learner.save_model(str(WORK/(arm+".cbm")))
    return oof


def proxy_score(feed,y,p):
    st,n=components(feed)
    rates=[]
    for k,m in zip(st,n):
        row=slice(k,k+m)
        target=y[row]
        k1=int(target.sum())
        if k1==0 or k1==m:continue
        ranks=rankdata(p[row])
        rates.append((ranks[target].sum()-k1*(k1+1)/2)/(k1*(m-k1)))
    ll=-np.where(y,np.log(np.maximum(p,1e-7)),np.log1p(-np.minimum(p,.9999999)))
    return dict(rows=len(p),confirmations=int(y.sum()),mixed_feeds=len(rates),within_feed_auc=float(np.mean(rates)),
                equal_feed_logloss=float(np.mean(np.add.reduceat(ll,st)/n)))


def main():
    d,b,fit,_=make_baseline()
    f,i,t,y,cal=[d[k] for k in ("f","i","t","y","prior")]
    keys,old,recent=arrays("val")
    np.testing.assert_array_equal(f,keys["feed_id"])
    np.testing.assert_array_equal(i,keys["item_id"])
    x=a(WORK,"features-val")
    future=a(WORK,"future-val").astype(bool)
    assert np.all(~(x[:,6]>0) | old) and np.all(~future.any(1) | recent)
    mask=(~old) & (x[:,4]>0)&(x[:,0]>0)&(x[:,5]==0)
    deploy=mask & ~recent
    st,n=components(f)
    uid=sup("val","uid").astype("i8")
    group=np.where(uid>0,uid,-f[st].astype("i8")-1)
    folds=np.repeat((group.astype("u8")*np.uint64(11400714819323198485)>>np.uint64(32))%3,n)
    waves={"early":(t>FIT_END)&(t<=TUNE_END),"late":t>TUNE_END}
    report={"training_rows":int((fit & mask).sum()),"training_proxy_confirmations":int(future[fit&mask,0].sum()),
            "deployment_counts":{},"graph_holdout":{},"ranking":{}}
    judge=official_scorer()
    base_eval={}
    for w,m in waves.items():
        report["deployment_counts"][w]={"eligible":int(deploy[m].sum()),"positives":int((y[m]@deploy[m].astype("f8")))}
        base_eval[w]=assess(b[m],f[m],i[m],y[m],judge)
    pred={}
    for arm in INPUTS:
        pred[arm]=forecasts(x,mask,future[:,0],fit,f,folds,arm)
        report["graph_holdout"][arm]={}
        for w,m in waves.items():
            h=m & mask & ~future[:,0]
            report["graph_holdout"][arm][w]=proxy_score(f[h],future[h,1],pred[arm][h])
        print("HOLD",arm,report["graph_holdout"][arm],flush=True)
    def guarded(v):
        return np.where(deploy,v,0).astype("f8")[:,None]
    arms={arm:guarded(v) for arm,v in pred.items()}
    arms["real_increment"]=guarded(pred["real"]-pred["degree"])
    arms["sham_increment"]=guarded(pred["sham"]-pred["degree"])
    ranges={}
    def evaluate(x,beta,weight):
        values=(b.astype("f8")+((x@beta)*weight)).astype("f4")
        out={}
        for w,m in waves.items():
            rc=assess(values[m],f[m],i[m],y[m],judge)
            out[w]=dict(ndcg=rc["summary"]["ndcg"],**compare(rc,base_eval[w],y[m]))
        return out
    for arm,v in arms.items():
        beta=target_fit(v[fit],b[fit].astype("f8"),y[fit],f[fit])
        vals=[float(per_feed_ndcg(f[cal],y[cal],(b[cal]+v[cal]@beta*q).astype("f4"))[1].mean()) for q in DOSES]
        weight=DOSES[int(np.argmax(vals))]
        ranges[arm]=(beta,weight)
        res=dict(beta=beta.tolist(),doses=DOSES,calibration=vals,weight=weight,selected=evaluate(v,beta,weight),full=evaluate(v,beta,1))
        report["ranking"][arm]=res
        print("RANK",arm,weight,[r["delta"] for r in res["selected"].values()],flush=True)
    for k in ("","_increment"):
        report["ranking"]["sham"+k]["real_coefficients"]=evaluate(arms["sham"+k],*ranges["real"+k])
    np.savez(WORK/"predictions.npz",**pred)
    (HERE/"results.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()

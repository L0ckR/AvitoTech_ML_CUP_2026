"""Test whether the freshest audience rescues listings with no old visitors; keep donor cohort 2 held out."""
import json
import numpy as np
from .stage import HERE,WORK,a
from .train import (model,INPUTS,proxy_score,DOSES,make_baseline,components,arrays,sup,assess,compare,
                    FIT_END,TUNE_END,official_scorer,per_feed_ndcg,target_fit)


def train_arm(arm,old,later,possible,buyfold,fit,f):
    use=INPUTS[arm]
    xs=[np.log1p(np.column_stack([old[:,use],v[:,use]])).astype("f4") for v in later]
    valid=possible[0]
    outcome=later[1][:,6]>0
    rows=np.flatnonzero(valid)
    _,n=components(f[rows])
    weights=np.zeros(len(f),"f4")
    weights[rows]=np.repeat(1/n,n)
    ps=np.zeros((3,len(f)),"f4")
    for k in (-1,0,1,2):
        train=valid & fit if k<0 else valid & fit & (buyfold!=k)
        w=weights[train]
        learner=model()
        learner.fit(xs[0][train],outcome[train],sample_weight=w/w.mean())
        if k<0:
            learner.save_model(str(WORK/("recent-"+arm+".cbm")))
        for h in range(3):
            predict=possible[h] & (~fit if k<0 else (fit & (buyfold==k)))
            ps[h,predict]=learner.predict_proba(xs[h][predict])[:,1]
    return ps


def main():
    d,b,fit,_=make_baseline()
    f,i,t,y,cal=[d[k] for k in ("f","i","t","y","prior")]
    _,old_flag,new_flag=arrays("val")
    first=a(WORK,"features-val")
    later=[a(WORK,f"features-recent-val-{k}") for k in range(3)]
    for v in later:
        assert np.all(~(v[:,6]>0) | new_flag)
    support=[(~old_flag)&(v[:,6]==0)&((v[:,0]+first[:,0])>0)&((v[:,4]+first[:,4])>0)&(v[:,5]==0) for v in later]
    no_old=first[:,4]==0
    gate=(~new_flag)&np.any(support,axis=0)
    hold=support[0] & (later[1][:,6]==0)
    y_graph=later[2][:,6]>0
    st,n=components(f)
    uid=sup("val","uid").astype("i8")
    key=np.where(uid>0,uid,-f[st].astype("i8")-1)
    buyfold=np.repeat((key.astype("u8")*np.uint64(11400714819323198485)>>np.uint64(32))%3,n)
    waves={"early":(t>FIT_END)&(t<=TUNE_END),"late":t>TUNE_END}
    judge=official_scorer()
    refs={w:assess(b[m],f[m],i[m],y[m],judge) for w,m in waves.items()}
    out={"coverage":{},"graph_holdout":{},"ranking":{}}
    signals={}
    for w,m in waves.items():
        out["coverage"][w]={"all_eligible":int(gate[m].sum()),"all_eligible_positives":int(np.sum(y[gate&m])),
                            "newly_eligible":int((gate&m&no_old).sum()),"newly_eligible_positives":int(np.sum(y[gate&m&no_old]))}
    for arm in INPUTS:
        ps=train_arm(arm,first,later,support,buyfold,fit,f)
        # Zero contribution from a fold with no evidence. Every source has the same size in expectation.
        signals[arm]=ps.mean(0).astype("f8")*gate
        out["graph_holdout"][arm]={}
        for w,m in waves.items():
            metrics={}
            for seg,s in (("all",np.ones(len(f),bool)),("no_old_visitors",no_old)):
                take=m&hold&s
                metrics[seg]=proxy_score(f[take],y_graph[take],ps[0,take])
            out["graph_holdout"][arm][w]=metrics
        print("HOLD",arm,[[v["all"]["within_feed_auc"],v["no_old_visitors"]["within_feed_auc"]] for v in out["graph_holdout"][arm].values()],flush=True)
    np.savez(WORK/"recent-scores.npz",**signals)
    signals["real_increment"]=signals["real"]-signals["degree"]
    signals["sham_increment"]=signals["sham"]-signals["degree"]
    for arm,signal in signals.items():
        x=signal[:,None]
        beta=target_fit(x[fit],b[fit].astype("f8"),y[fit],f[fit])
        cal_scores=[float(per_feed_ndcg(f[cal],y[cal],(b[cal]+x[cal]@beta*q).astype("f4"))[1].mean()) for q in DOSES]
        chosen=DOSES[int(np.argmax(cal_scores))]
        result=dict(weight=chosen,beta=beta.tolist(),doses=DOSES,calibration=cal_scores)
        for w,m in waves.items():
            result[w]={}
            for design,q in (("selected",chosen),("full",1.),("new_items_only",chosen)):
                residual=(x[m]@beta)*(no_old[m] if design=="new_items_only" else 1)
                values=(b[m].astype("f8")+residual*q).astype("f4")
                score=assess(values,f[m],i[m],y[m],judge)
                result[w][design]=dict(ndcg=score["summary"]["ndcg"],**compare(score,refs[w],y[m]))
        out["ranking"][arm]=result
        print("RANK",arm,chosen,[result[w]["selected"]["delta"] for w in waves],flush=True)
    (HERE/"contemporary.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    main()

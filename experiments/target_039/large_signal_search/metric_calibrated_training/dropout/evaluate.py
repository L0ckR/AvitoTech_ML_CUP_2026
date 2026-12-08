"""Compare predictive probabilities with deterministic scores and local variance permutations."""
import json
import numpy as np
import polars as pl
from numpy.polynomial.hermite_e import hermegauss
from scipy.special import expit
from .moments import HERE,WORK,SEEDS
from ...sequential_transducer.context_readout.fit import make_baseline
from ...target_guided_updates.evaluate import FIT_END,TUNE_END,components,assess,compare,official_scorer,per_feed_ndcg
from ...supervised_item_identity.trajectory_choice.intent_filter.fit import target_fit

NODES,WEIGHTS=hermegauss(24)
WEIGHTS=WEIGHTS/np.sqrt(2*np.pi)
SCALES=(0.,.25,.5,1.)


def integrate(mu,var,st,n):
    maximum=np.repeat(np.maximum.reduceat(mu+.5*var,st),n)
    item_mean=np.exp(mu+.5*var-maximum)
    item_var=item_mean**2*np.expm1(var)
    other_mean=np.repeat(np.add.reduceat(item_mean,st),n)-item_mean
    other_var=np.maximum(0,np.repeat(np.add.reduceat(item_var,st),n)-item_var)
    logvar=np.log1p(other_var/np.maximum(other_mean**2,1e-40))
    sig=np.sqrt(var+logvar)
    loc=mu-maximum-np.log(np.maximum(other_mean,1e-20))+.5*logvar
    pred=sum(w*expit(loc+v*sig) for v,w in zip(NODES,WEIGHTS))
    return pred/np.repeat(np.add.reduceat(pred,st),n)


def probability(v,st,n):
    e=np.exp(v-np.repeat(np.maximum.reduceat(v,st),n))
    return e/np.repeat(np.add.reduceat(e,st),n)


def construct(split):
    keys=pl.read_parquet(WORK/(split+"-keys.parquet"))
    f=keys["feed_id"].to_numpy()
    item=keys["item_id"].to_numpy()
    st,n=components(f)
    x=np.load(WORK/(split+"-moments.npy"),mmap_mode="r")
    v=x[:,:,0].mean(1)
    group=np.repeat(np.arange(len(n)),n)
    order=np.lexsort((item,-v,f))
    ranks=np.empty(len(f),"i4")
    ranks[order]=np.arange(len(f))-np.repeat(st,n)
    bucket=group*1024+ranks//8
    rng=np.random.default_rng(66147)
    initial=np.argsort(bucket,kind="stable")
    alt=np.lexsort((rng.random(len(f)),bucket))
    change=np.empty(len(f),"i4");change[initial]=alt
    assert np.array_equal(bucket,bucket[change])
    res={k:np.zeros(len(f),"f8") for k in ("mean_only","probability","sham")}
    for z in range(len(SEEDS)):
        raw,mu,var=x[:,z,:].astype("f8").T
        correction=mu-raw
        p=probability(raw,st,n)
        for a,mean,variance in (("probability",mu,var),("sham",raw+correction[change],var[change])):
            res[a]+=np.log(integrate(mean,variance,st,n)/p)/len(SEEDS)
        res["mean_only"]+=np.log(probability(mu,st,n)/p)/len(SEEDS)
    if not all(np.isfinite(v).all() for v in res.values()): raise ValueError("Invalid integrated probability")
    return keys,res


def audit():
    q=np.load(WORK/"simulation.npz")
    row=q["row"];sim=q["sim"];offset=q["start"]
    x=np.load(WORK/"val-moments.npy",mmap_mode="r")[row,0,:].astype("f8")
    raw,mu,v=x.T
    st=offset[:-1];n=np.diff(offset)
    pred=integrate(mu,v,st,n)
    uncorrected=probability(raw,st,n)
    def rmse(a,b):
        return float(np.mean((a-b)**2)**.5)
    # The probability estimates are noisy. The estimated SE here is for mean logits only.
    out=dict(rows=len(row),feeds=len(n),dropout_mean_logit_rmse=rmse(mu,sim[:,0]),
             deterministic_logit_rmse=rmse(raw,sim[:,0]),mc_mean_logit_rms_se=float(np.sqrt(sim[:,1].mean()/4096)),
             mean_estimated_variance=float(v.mean()),mean_observed_variance=float(sim[:,1].mean()),
             variance_pearson=float(np.corrcoef(v,sim[:,1])[0,1]),
             log_probability_rmse=rmse(np.log(pred),np.log(sim[:,2])),
             uncorrected_log_probability_rmse=rmse(np.log(uncorrected),np.log(sim[:,2])),
             correlation_with_observed_correction=float(np.corrcoef(np.log(pred/uncorrected),np.log(sim[:,2]/uncorrected))[0,1]))
    (HERE/"audit.json").write_text(json.dumps(out,indent=2)+"\n")
    return out


def main():
    keys,sig=construct("val")
    d,b,old,_=make_baseline()
    f,i,t,y,cal=[d[k] for k in ("f","i","t","y","prior")]
    np.testing.assert_array_equal(f,keys["feed_id"]);np.testing.assert_array_equal(i,keys["item_id"])
    base_score=np.load(WORK/"val-moments.npy",mmap_mode="r")[:,:,0].mean(1)
    # Primary comparison uses the real masks; independent control permutes the same marginal inputs.
    validate=audit()
    judge=official_scorer()
    waves={"early":(t>FIT_END)&(t<=TUNE_END),"late":t>TUNE_END}
    refs={k:assess(b[m],f[m],i[m],y[m],judge) for k,m in waves.items()}
    pre={k:assess(base_score[m],f[m],i[m],y[m],judge) for k,m in waves.items()}
    report={"mc_audit":validate,"base_ndcg":{k:v["summary"]["ndcg"] for k,v in refs.items()},"models":{}}
    for arm,v in sig.items():
        beta=target_fit(v[old,None],b[old].astype("f8"),y[old],f[old])[0]
        cal_scores=[float(per_feed_ndcg(f[cal],y[cal],(b[cal].astype("f8")+v[cal]*beta*q).astype("f4"))[1].mean()) for q in SCALES]
        scale=SCALES[int(np.argmax(cal_scores))]
        res={"coefficient":float(beta),"scale":scale,"calibration":cal_scores,
             "feature_quantiles":np.quantile(v,[0,.1,.5,.9,1.]).tolist()}
        for k,m in waves.items():
            res[k]={}
            for name,basis,alpha,ref in (("unit",b,1.,refs[k]),("selected",b,beta*scale,refs[k]),("production_alone",base_score,1.,pre[k])):
                value=(basis[m].astype("f8")+v[m]*alpha).astype("f4")
                pred=assess(value,f[m],i[m],y[m],judge)
                res[k][name]=dict(ndcg=pred["summary"]["ndcg"],**compare(pred,ref,y[m]))
        report["models"][arm]=res
        print(arm,[(k,res[k]["unit"]["delta"],res[k]["selected"]["delta"]) for k in waves],flush=True)
    report["sham_at_personal_scale"]={}
    actual=report["models"]["probability"]
    for k,m in waves.items():
        value=(b[m].astype("f8")+sig["sham"][m]*actual["coefficient"]*actual["scale"]).astype("f4")
        pred=assess(value,f[m],i[m],y[m],judge)
        report["sham_at_personal_scale"][k]=compare(pred,refs[k],y[m])
    (HERE/"results.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()

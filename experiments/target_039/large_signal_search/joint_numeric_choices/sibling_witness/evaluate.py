"""Propagate evidence from a witnessed listing to unwitnessed siblings before the show."""
import json
from pathlib import Path

import numpy as np
from ...exact_covisits.recent.evaluate import arrays
from ...sequential_transducer.context_readout.fit import make_baseline
from ...supervised_item_identity.trajectory_choice.intent_filter.fit import target_fit
from ...target_guided_updates.evaluate import FIT_END, TUNE_END, assess, compare, components, official_scorer, per_feed_ndcg, sup

HERE=Path(__file__).resolve().parent
DOSES=(0.,.25,.5,1.)


def evidence(cat,bins,marks,recipient):
    groups=int(cat.max()+1)
    bincount=np.bincount(bins,minlength=10)
    sizes=np.bincount(cat*10+bins,minlength=groups*10).reshape(groups,10)
    flag=np.any(marks,axis=1)
    # The recipient may be marked by the artificial assignment. Exclude its own label.
    cnt=np.bincount(cat,weights=flag,minlength=groups)[cat]-flag
    support=recipient & (cnt>0)
    fields=[]
    for source in marks.T:
        marked_by_bin=np.bincount(bins,weights=source,minlength=10)
        expected_per_bin=np.divide(marked_by_bin,bincount,out=np.zeros(10),where=bincount>0)
        expected=(sizes@expected_per_bin)[cat]-expected_per_bin[bins]
        # For other group members in this same decile, estimate prevalence without
        # the recipient. A singleton decile has no such group members.
        excluding_self=np.divide(marked_by_bin[bins]-source,bincount[bins]-1,
                                 out=np.zeros(len(cat)),where=bincount[bins]>1)
        expected+=(sizes[cat,bins]-1)*(excluding_self-expected_per_bin[bins])
        expected=np.maximum(expected,0.)
        actual=np.bincount(cat,weights=source,minlength=groups)[cat]-source
        fields.append((actual-expected)/np.sqrt(1+expected))
    return support,np.column_stack(fields)


def calculate(feed,item,category,base,marks):
    starts,sizes=components(feed)
    signals={k:np.zeros((len(feed),3),dtype="f4") for k in ("real","sham","common")}
    for s,n in zip(starts,sizes):
        ix=slice(s,s+n)
        order=np.lexsort((item[ix],-base[ix]))
        bins=np.empty(n,dtype="i4")
        bins[order]=np.arange(n)*10//n
        selected=marks[ix]
        recipient=~np.any(selected,axis=1)
        rng=np.random.default_rng(89631+int(feed[s]))
        donor=np.lexsort((rng.random(n),bins))
        target=np.argsort(bins,kind="stable")
        shuffled=np.empty_like(selected)
        shuffled[target]=selected[donor]
        own,full=evidence(category[ix],bins,selected,recipient)
        other,noise=evidence(category[ix],bins,shuffled,recipient)
        for k,mask,x in (("real",own,full),("sham",other,noise),("common",own,noise)):
            signals[k][ix,0]=mask
            signals[k][ix,1:]=x*mask[:,None]
    return signals


def main():
    d,b,fit,_=make_baseline()
    f,i,y,t,cal=(d[k] for k in ("f","i","y","t","prior"))
    keys,old,new=arrays("val")
    for col,v in (("feed_id",f),("item_id",i)):
        np.testing.assert_array_equal(keys[col],v)
    cat=sup("val","cat").astype("i4")
    np.testing.assert_array_equal(sup("val","item"),i)
    marks=np.column_stack((old,new)).astype(bool)
    sig=calculate(f,i,cat,b,marks)
    # A positive marker cannot be propagated onto the candidate that produced it.
    assert not sig["real"][marks.any(axis=1)].any()
    waves={"early":(t>FIT_END)&(t<=TUNE_END),"late":t>TUNE_END}
    judge=official_scorer()
    ref={w:assess(b[m],f[m],i[m],y[m],judge) for w,m in waves.items()}
    coverage={}
    for w,m in waves.items():
        a,n=components(f[m])
        hit=sig["real"][m,0].astype(bool)
        coverage[w]={"feeds":len(n),"with_recipients":int(np.maximum.reduceat(hit,a).sum()),
                     "candidates":len(hit),"recipients":int(hit.sum()),"positives":int(y[m].sum()),
                     "covered_positives":int(y[m]@hit.astype("f8"))}
    arms={"real":sig["real"],"availability":sig["real"][:,:1],"sham":sig["sham"],"common":sig["common"]}
    result={}
    fitted={}
    def prediction(x,beta,alpha):
        if alpha==0:return b
        return (b.astype("f8")+(x@beta)*alpha).astype("f4")
    for k,x in arms.items():
        beta=target_fit(x[fit].astype("f8"),b[fit].astype("f8"),y[fit],f[fit])
        cal_scores=[per_feed_ndcg(f[cal],y[cal],prediction(x,beta,s)[cal])[1].mean() for s in DOSES]
        scale=DOSES[int(np.argmax(cal_scores))]
        fitted[k]=(beta,scale)
        result[k]=dict(beta=beta.tolist(),scale=scale,calibration=cal_scores)
    def report(pred):
        out={}
        for w,m in waves.items():
            actual=assess(pred[m],f[m],i[m],y[m],judge)
            out[w]=dict(ndcg=float(actual["summary"]["ndcg"]),**compare(actual,ref[w],y[m]))
        return out
    for k,x in arms.items():
        beta,scale=fitted[k]
        result[k]["selected"]=report(prediction(x,beta,scale))
        result[k]["full"]=report(prediction(x,beta,1.))
        if k in ("sham","common"):
            result[k]["real_weights"]=report(prediction(x,*fitted["real"]))
    doc=dict(coverage=coverage,doses=DOSES,models=result)
    (HERE/"results.json").write_text(json.dumps(doc,indent=2)+"\n")
    for k,r in result.items():print(k,r["scale"],[v["delta"] for v in r["selected"].values()],flush=True)


if __name__=="__main__":
    main()

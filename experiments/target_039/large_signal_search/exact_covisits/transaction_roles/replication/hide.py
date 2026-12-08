"""Remove only independently contributed exact links and try to reconstruct their rank value."""
import ctypes
import json
import numpy as np
from .graph import FRESH, HERE, WORK, a
from .stage import OUT
from .train import DOSES,make_baseline,components,FIT_END,TUNE_END,arrays,assess,compare,official_scorer,per_feed_ndcg,target_fit


def residual_group():
    folder=FRESH/"val"
    cols=["hist_off","history","query_off","query_item","indptr","docs"]
    graph=[a(folder,k) for k in cols]
    src=a(WORK,"future")
    # Excluded and repeated donors formed part of the submitted fresh flag. Restore their own separate incidence.
    blocked=np.where(src<0,0,-1).astype("i4")
    out=np.zeros((len(graph[3]),2),"u1")
    dll=ctypes.CDLL(str(sorted(WORK.glob("kernel-*.so"))[-1]))
    dll.future_labels(len(graph[0])-1,len(src),*[ctypes.c_void_p(g.ctypes.data) for g in (*graph,blocked,out)])
    return out[:,0].astype(bool)


def main():
    d,b,fit,_=make_baseline()
    f,i,t,y,cal=[d[k] for k in ("f","i","t","y","prior")]
    waves={"early":(t>FIT_END)&(t<=TUNE_END),"late":t>TUNE_END}
    _,old,recent=arrays("val")
    fresh=a(WORK,"future-val").astype(bool)
    other=residual_group()
    assert np.array_equal(other | fresh.any(1),recent)
    x=a(WORK,"features-val")
    observed=(~old)&(x[:,4]>0)&(x[:,0]>0)&(x[:,5]==0)
    eligible=observed & ~fresh[:,0] & ~other
    hidden=eligible & fresh[:,1]
    probs=np.load(WORK/"predictions.npz")
    calibration=json.loads((HERE.parents[1]/"recent/submission.json").read_text())["calibration"]
    bonus=calibration["coef"][2]/calibration["scale"][1]
    judge=official_scorer()
    stripped=(b.astype("f8")-hidden*bonus).astype("f4")
    out={"bonus_in_submitted_score_units":bonus,"waves":{},"reweight":{}}
    for w,m in waves.items():
        def score(v):
            return assess(v[m],f[m],i[m],y[m],judge)
        stripped_eval=score(stripped)
        out["waves"][w]={"eligible":int(eligible[m].sum()),"hidden":int(hidden[m].sum()),
                         "hidden_positives":int(y[m]@hidden[m].astype("f8")),"restored":compare(score(b),stripped_eval,y[m])}
        for arm,v in probs.items():
            reconstructed=(stripped.astype("f8")+eligible*v.astype("f8")*bonus).astype("f4")
            out["waves"][w][arm]=compare(score(reconstructed),stripped_eval,y[m])
    # A separate one-coefficient interaction: conditional on the submitted fresh witness actually existing,
    # does the prospect of independent replication predict whether that listing deserves a higher score?
    support=observed & recent
    for arm,v in probs.items():
        unit=float(v[fit & support].mean())
        design=(support*(v.astype("f8")-unit))[:,None]
        beta=target_fit(design[fit],b[fit].astype("f8"),y[fit],f[fit])
        ds=(design@beta)
        cal_scores=[float(per_feed_ndcg(f[cal],y[cal],(b[cal]+ds[cal]*q).astype("f4"))[1].mean()) for q in DOSES]
        selected=DOSES[int(np.argmax(cal_scores))]
        res={"center":unit,"beta":float(beta[0]),"weight":selected,"calibration":cal_scores}
        for w,m in waves.items():
            r=assess(b[m],f[m],i[m],y[m],judge)
            res[w]={}
            for armname,q in (("selected",selected),("fixed",1.)):
                adjusted=(b[m].astype("f8")+ds[m]*q).astype("f4")
                current=assess(adjusted,f[m],i[m],y[m],judge)
                res[w][armname]=compare(current,r,y[m])
        out["reweight"][arm]=res
    (HERE/"hidden-bank.json").write_text(json.dumps(out,indent=2)+"\n")
    for w,stats in out["waves"].items():print(w,[(j,stats[j]["delta"]) for j in ("restored","real","sham","degree")])
    for name,stats in out["reweight"].items():print(name,stats["weight"],[stats[w]["selected"]["delta"] for w in waves])


if __name__=="__main__":
    main()

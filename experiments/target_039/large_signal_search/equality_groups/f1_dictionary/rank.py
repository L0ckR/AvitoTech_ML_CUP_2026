"""Quantify the sharp NDCG budget and transfer of earlier f1 catalogue classes."""
import json
import numpy as np
import polars as pl
from scipy.optimize import minimize

from .replication import WORK,HERE,RAW_VAL,LO,HI
from ..replication_val import observed
from ...choice_expert.evaluate import prepare,components,centered,ranked_metrics,official_scorer,FIT_END,TUNE_END


def matrix():
    with np.load(WORK/"dictionary.npz") as z:
        ids,classes,core=(z[n] for n in ("ids","group","core"))
    def look(x):
        j=np.searchsorted(ids,x).clip(max=len(ids)-1)
        ok=ids[j]==x
        return np.where(ok,classes[j],0),ok&core[j]
    raw,fit,rank,anchor=prepare()
    f,i,y,t=(raw[c].to_numpy() for c in ("feed_id","item_id","target","timestamp"))
    st,sz=components(f); end=st+sz
    cols=["feed_id","category_id","item_id","f1","history__item_id","history__category_id","timestamp","user_id"]
    meta=pl.read_parquet(str(RAW_VAL/"impressions/*.parquet"),columns=cols).sort("feed_id")
    assert meta.select(pl.col("item_id").list.set_intersection(pl.col("history__item_id")).list.len().sum()).item()==0
    cand=meta.select("feed_id","category_id","item_id","f1").explode("category_id","item_id","f1").sort("feed_id","item_id")
    assert np.array_equal(cand["item_id"],i)
    gc,cm=look(i)
    known=gc>0
    cat=cand["category_id"].to_numpy()
    val=cand["f1"].to_numpy()
    hx=[]; hc=[]; hfreq=[]; modes=[]
    for h,c,l,r in zip(meta["history__item_id"],meta["history__category_id"],st,end):
        hi=h.to_numpy(); cats=c.to_numpy()
        _,p=np.unique(hi,return_index=True); p=np.sort(p[hi[p]>0])
        hg=look(hi[p])[0];hx.append(hg); hc.append(cats[p]); hfreq.append(int((hg>0).sum()))
        modes.append(int(np.bincount(cat[l:r],minlength=54).argmax()))
    uid=meta["user_id"].to_numpy()
    wave=(t[st]>FIT_END).astype(int)+(t[st]>TUNE_END).astype(int)
    pool=np.flatnonzero(wave==0)
    rng=np.random.default_rng(408133)
    modes=np.asarray(modes)
    hfreq=np.array(hfreq)
    hd=np.digitize(hfreq,[1,2,4,8,16])
    donor=[]
    for j in range(len(meta)):
        ok=pool[(pool!=j)&((uid[j]==0)|(uid[pool]!=uid[j]))]
        exact=ok[(modes[ok]==modes[j])&(hd[ok]==hd[j])]
        if len(exact)==0: exact=ok[modes[ok]==modes[j]]
        donor.append(rng.choice(exact if len(exact) else ok))
    h_coverage=np.array([len(h) for h in hx])
    base=np.zeros((len(raw),2),np.float32)
    own=np.zeros((len(raw),3),np.float32); sham=np.zeros_like(own)
    rep=np.zeros((3,12),np.int64); inferred=np.zeros(len(raw),bool)
    for j,(l,r) in enumerate(zip(st,end)):
        gx=gc[l:r].copy()
        values=val[l:r]; categ=cat[l:r]
        eligible=(values>LO)&(values<HI)&(gx>0)
        if eligible.sum()>1:
            rep[wave[j]]+=observed(gx[eligible],values[eligible].view("u4"),categ[eligible])
        # Direct labels remain fixed. Extend a queried slate to unlabelled peers only with two agreeing anchors.
        idx=np.lexsort((values,categ))
        cuts=np.flatnonzero((np.diff(values[idx])!=0)|(np.diff(categ[idx])!=0))+1
        for cell in np.split(idx,cuts):
            if len(cell)<3 or not LO<values[cell[0]]<HI: continue
            positives=gx[cell];positives=positives[positives>0]
            if len(positives)>=2 and positives.min()==positives.max():
                add=cell[gx[cell]==0]
                gx[add]=positives[0]
                inferred[l+add]=True
        base[l:r]=np.column_stack((known[l:r],inferred[l:r]))
        for index,dest in ((j,own),(donor[j],sham)):
            h=hx[index]
            if not len(h) or not np.any(gx):continue
            match=(gx[:,None]==h)&(gx[:,None]>0)
            z=match.sum(axis=1)
            recent=match@np.exp2(-np.arange(len(h),dtype=float)/24)
            dest[l:r]=np.column_stack((z>0,np.log1p(z),np.log1p(recent)))
    return f,i,y,t,rank,fit,anchor,st,sz,base,own,sham,rep,hfreq,h_coverage


def fit_and_apply(x,anchor,f,y,fit,st,sz):
    q=np.column_stack([centered(v.astype(float),st,sz) for v in x.T])
    scale=q[fit].std(axis=0).clip(.02)
    q=q/scale
    full=np.column_stack((anchor,q)); xx=full[fit]
    st0,s=components(f[fit]); yy=y[fit].astype(float)
    yy/=np.repeat(np.add.reduceat(yy,st0),s)
    def loss(w):
        v=xx@w; ex=np.exp(v-np.repeat(np.maximum.reduceat(v,st0),s));p=ex/np.repeat(np.add.reduceat(ex,st0),s)
        return -yy@np.log(p.clip(1e-100))/len(st0)+.01*(w[1:]@w[1:]),xx.T@(p-yy)/len(st0)+np.r_[0.,.02*w[1:]]
    sol=minimize(loss,np.r_[1.,np.zeros(q.shape[1])],jac=True,method="L-BFGS-B",bounds=[(.05,8)]+[(None,None)]*q.shape[1])
    assert sol.success
    return (full@sol.x).astype("f4"),sol.x.tolist()


def main():
    f,i,y,t,rank,fit,anchor,st,sz,base,own,sham,rep,hfreq,hsize=matrix()
    hit=own[:,0]>0
    scores={"incumbent":rank}; coeff={}
    for key,x in (("coverage",base),("personal",np.column_stack((base,own))),("donor",np.column_stack((base,sham)))):
        scores[key],coeff[key]=fit_and_apply(x,anchor,f,y,fit,st,sz)
    ev=official_scorer()
    report={"fit_feeds":int(np.unique(f[fit]).size),"exact_candidate_and_history_id_overlaps":0,"weights":coeff,"waves":{}}
    for phase,(phase_name,mask) in enumerate((("fit",t<=FIT_END),("early",(t>FIT_END)&(t<=TUNE_END)),("late",t>TUNE_END))):
        fold=mask[st]; yy=y[mask]; ff=f[mask];ii=i[mask]; r=rank[mask]; supported=hit[mask]
        n,pos,tru,both=rep[phase,4:8]
        per={};top={}
        for k,v in scores.items():
            per[k],top[k]=ranked_metrics(v[mask],ff,ii,yy)
            if phase:
                p=ev(pl.DataFrame({"feed_id":ff,"target":yy,"score":v[mask].astype("f4")}))
                np.testing.assert_allclose(per[k].mean(),p["ndcg"],atol=1e-12)
        def oracle(rows):
            promote=np.where(rows&(yy>0),r+1000,r)
            bidirectional=np.where(rows&(yy==0),r-1000,promote)
            return {k:float((ranked_metrics(v,ff,ii,yy)[0]-per["incumbent"]).mean()) for k,v in (("all_supported_positives_to_front",promote),("also_all_supported_negatives_to_back",bidirectional))}
        b_rate=(base[mask].sum(axis=1)>0)
        permute={}
        for k in scores:
            delta=per[k]-per["incumbent"]
            permute[k]={"ndcg":float(per[k].mean()),"delta":float(delta.mean()),"feeds_up":int((delta>1e-12).sum()),"feeds_down":int((delta< -1e-12).sum()),
                "positives_to_top1":int(((yy[top[k]]>0)&(yy[top["incumbent"]]==0)).sum()),"positives_lost_top1":int(((yy[top[k]]==0)&(yy[top["incumbent"]]>0)).sum())}
        matched_feed=np.maximum.reduceat(supported,fst:=np.r_[0,1+np.flatnonzero(np.diff(ff))])
        report["waves"][phase_name]={"n_rows":int(mask.sum()),"n_feeds":int(fold.sum()),"n_positive":int(yy.sum()),
          "direct_candidate_ids":int(base[mask,0].sum()),"additional_candidate_ids_from_two_slate_anchors":int(base[mask,1].sum()),
          "queries_with_known_history_event":int((hfreq[fold]>0).sum()),"known_unique_history_events":int(hfreq[fold].sum()),"all_unique_history_events":int(hsize[fold].sum()),
          "query_and_real_history_class_matched":{"candidates":int(supported.sum()),"positives":int(yy[supported].sum()),"feeds":int(matched_feed.sum()),"share":float(supported.mean())},
          "query_and_donor_history_class_matched":int((sham[mask,0]>0).sum()),
          "dictionary_geometry_inside_category_before_query_imputation":{"eligible_pairs":int(n),"same_dictionary":int(pos),"same_current_raw_f1":int(tru),"both":int(both),"precision":float(both/pos) if pos else None,"chance":float(tru/n) if n else None},
          "oracle_matched_to_real_history":oracle(supported),"oracle_all_assigned_candidates":oracle(b_rate),"scores":permute,
          "own_minus_donor":float((per["personal"]-per["donor"]).mean()),"own_minus_coverage":float((per["personal"]-per["coverage"]).mean())}
    (HERE/"ranking.json").write_text(json.dumps(report,indent=2)+"\n")
    for k in ("early","late"):
        v=report["waves"][k]; print(k,v["query_and_real_history_class_matched"],v["oracle_matched_to_real_history"],v["scores"]["personal"],flush=True)


if __name__=="__main__":main()

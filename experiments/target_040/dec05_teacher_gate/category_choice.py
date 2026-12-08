"""Estimate a category's total click mass with a train-only exposure offset, holding item odds within it fixed."""
import json

import lightgbm as lgb
import numba as nb
import numpy as np
from avito_ranker.data.flatten import read_flat

from ..dec04_readout.ridge import score,zscore
from ..dec04_stack import scores
from ..dec05_history_choice.evaluate import teacher_members
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_views.evaluate import ANCHOR,SOURCE
from ..fdx_pilot import blend
from .fit import source
from .offset_pool import exposure
from .trees import matrix,OUT

DEST=OUT/"category-choice"
ARMS=("slate","permuted_history","factual_history")
ROUNDS=100


@nb.njit
def history_features(cats,group_off,counts,ho,h,history,kind,origin):
    out=np.zeros((len(cats),9),np.float32)
    for f in range(len(h)):
        start=group_off[f]
        cat=cats[start:start+counts[f]]
        out[start:start+counts[f],0]=257
        for t in range(h[f]):
            at=ho[f]+t
            i=np.searchsorted(cat,history[at])
            if i>=len(cat) or cat[i]!=history[at]:
                continue
            j=start+i
            out[j,0]=min(out[j,0],t)
            out[j,1+int(t>=8)+int(t>=32)+int(t>=96)]+=1
            out[j,5]+=1/(1+t*.1)
            out[j,6]+=kind[at]==1
            out[j,7]+=kind[at]!=1
            out[j,8]+=(origin[at]==1 and kind[at]==1)
    return np.log1p(out)


def packed(split,t,members,y=None,offset=None):
    raw,n,native,names,rows=matrix(split,t,members)
    # Exposure-derived inputs only enter the frozen training offset.
    feed=np.repeat(np.arange(len(n)),n)
    cat=raw[:,names.index("category")].astype("i4")
    order=np.lexsort((cat,feed))
    sorted_f,sorted_c=feed[order],cat[order]
    start=np.r_[0,np.flatnonzero((np.diff(sorted_f)!=0)|(np.diff(sorted_c)!=0))+1]
    gc,gf=sorted_c[start],sorted_f[start]
    group_size=np.diff(np.r_[start,len(order)])
    count=np.bincount(gf,minlength=len(n)); off=count.cumsum()-count
    inv=np.empty(len(order),"i4")
    inv[order]=np.repeat(np.arange(len(gc),dtype="i4"),group_size)
    def mass(b):
        ps=b[order].astype("f8")
        hi=np.maximum.reduceat(ps,start)
        return hi+np.log(np.add.reduceat(np.exp(ps-np.repeat(hi,group_size)),start))
    logmass=mass(native)
    feats=[gc,group_size,n[gf],count[gf],t["H"].to_numpy()[gf],logmass]
    fields=["category","number_in_category","slate","number_categories","history_length","native_mass"]
    for j,k in enumerate(names):
        if k in ("category","history_size","slate_size"):
            continue
        a=raw[order,j]
        ok=np.isfinite(a)
        num=np.add.reduceat(ok.astype("i4"),start)
        mean=np.add.reduceat(np.where(ok,a,0),start)/np.maximum(num,1)
        high=np.maximum.reduceat(np.where(ok,a,-np.inf),start)
        mean[num==0]=np.nan
        high[num==0]=np.nan
        feats.extend((mean,high))
        fields.extend((f"mean_{k}",f"max_{k}"))
    del raw
    hist=history_features(gc,off,count,t["hist_off"].to_numpy(),t["H"].to_numpy(),
                          read_flat(split,"hist_category_id"),read_flat(split,"hist_event_type"),read_flat(split,"hist_event_source"))
    # Within each feed randomize the recipient of the history columns among groups of similar native mass.
    rng=np.random.default_rng(92173)
    rank_order=np.lexsort((rng.random(len(gc)),logmass,gf))
    local_rank=np.arange(len(gc))-off[gf]
    blocks=np.empty(len(gc),"i4"); blocks[rank_order]=local_rank//4
    perm=np.lexsort((rng.random(len(gc)),blocks,gf))
    by_block=np.lexsort((np.arange(len(gc)),blocks,gf))
    null=hist.copy();null[by_block]=hist[perm]
    assert np.array_equal(gf[by_block],gf[perm])
    x=np.ascontiguousarray(np.column_stack(feats),dtype="f4")
    extra=["first","events_0_7","events_8_31","events_32_95","events_96_255","decayed","et1","other_type","feed_open"]
    target=None if y is None else np.add.reduceat(y[order].astype("f4"),start)
    initial=None if offset is None else mass(native+offset)
    return x,hist,null,n,native,inv,gf,count,target,initial,fields,extra


def design(x,hist,null,arm):
    return x if arm=="slate" else np.column_stack((x,hist if arm=="factual_history" else null))


def train():
    t,members,y,role,prob,original=source()
    n=t["M"].to_numpy()
    g=np.repeat(np.arange(len(n)),n)
    fix=exposure(t,role,prob,n,n.cumsum()-n,g)
    x,hist,null,n,native,inv,gf,count,click,initial,fields,extra=packed("train",t,members,y,fix)
    left,later=role==0,role==1
    ix=left[gf]
    count_fit=count[left]; start=count_fit.cumsum()-count_fit
    sizes=np.repeat(np.arange(len(start)),count_fit)
    positive=click[ix]; total=np.add.reduceat(positive,start)
    target=positive/np.maximum(total[sizes],1)
    bias=initial[ix]
    def objective(raw,_):
        s=raw+bias
        top=np.maximum.reduceat(s,start)
        ex=np.exp(s-top[sizes])
        p=ex/np.add.reduceat(ex,start)[sizes]
        used=(total[sizes]>0)
        return used*(p-target),np.maximum(used*p*(1-p),1e-8)
    book={"source_split":original["split"],"fit_feeds":int(left.sum()),"fit_category_rows":int(ix.sum()),
          "held_feeds":int(later.sum()),"history_placebo":"shuffle category history features within native-mass four-category blocks",
          "objective":"Conditional multinomial on category click counts at fixed native+exposure logsumexp offset","source_held":{},"transfer_weight":.125}
    fitted={}
    for arm in ARMS:
        path=DEST/f"{arm}.lgb"
        xx=design(x,hist,null,arm)
        if path.is_file():
            tree=lgb.Booster(model_file=str(path))
        else:
            d=lgb.Dataset(xx[ix],label=target,feature_name=fields if arm=="slate" else [*fields,*extra])
            tree=lgb.train(dict(objective=objective,verbosity=-1,num_threads=2,num_leaves=23,learning_rate=.04,
                                lambda_l2=10,min_data_in_leaf=96,seed=192788,force_col_wise=True,feature_pre_filter=False),
                           d,num_boost_round=ROUNDS)
            pending=path.with_suffix(".pending")
            tree.save_model(pending);pending.replace(path)
        by_group=tree.predict(xx,num_threads=2).astype("f4")
        score_all=native+by_group[inv]
        book["source_held"][arm]=float(score(n[later],y[later[g]],score_all[later[g]]).mean())
        fitted[arm]=tree
        print(arm,book["source_held"][arm],flush=True)
    return fitted,book


def main():
    DEST.mkdir(exist_ok=True,parents=True)
    trees,rep=train()
    old=lgb.Booster(model_file=str(OUT/"residual.lgb"))
    v,g,labels,t,kt,masks,_=split_data()
    u,f,y=v["user_id"].to_numpy(),v["feed_id"].to_numpy(),labels["target"].to_numpy()
    for split,tab in (("val",v),("test",t)):
        members=teacher_members(split)
        x,hist,null,n,native,inv,gf,count,_,_,fields,extra=packed(split,tab,members)
        pred={arm:native+tree.predict(design(x,hist,null,arm),num_threads=2).astype("f4")[inv] for arm,tree in trees.items()}
        del x
        original,_,_,_,_=matrix(split,tab,members)
        delta=zscore(native+old.predict(original,num_threads=2).astype("f4"),n)-zscore(native,n)
        del original
        stud=zscore(zscore(np.load(SOURCE/f"early-{split}.npy"),n),n)
        for mode in (("oof","temporal") if split=="val" else ("test",)):
            inc=.875*zscore(np.load(ANCHOR/f"{mode}.npy"),n)+.125*stud+.125*delta
            final=inc+.125*(zscore(pred["factual_history"],n)-zscore(native,n))
            if mode=="test":
                rep["submission"]=blend.serialize_submission(DEST/"submission.parquet",final,kt,blend.TEMPLATE)
                break
            mask=masks["all" if mode=="oof" else "late"]
            all_scores={**pred,"native":native,"source_tree":inc,"fixed":final}
            per={k:score(n,y,b)[mask] for k,b in all_scores.items()}
            met={}
            for k,b in all_scores.items():
                obs,sig=scores.official_report(labels,b,v,g,{"held":mask})
                np.testing.assert_allclose(obs["held"],per[k].mean(),atol=2e-10,rtol=0)
                met[k]=obs["held"]
            for a,b in (("factual_history","permuted_history"),("factual_history","native"),("fixed","source_tree")):
                met[a+"_minus_"+b]=blend.pair(per[a],per[b],u[mask],f[mask])
            rep[mode],rep["organizer"]=met,sig
    out=DEST/"results.json"
    if out.exists() and json.loads(out.read_text())!=rep:raise ValueError("Rebuilt result differs")
    out.write_text(json.dumps(rep,indent=2,allow_nan=False)+"\n")
    print(rep["oof"],rep["temporal"],rep["submission"],flush=True)


if __name__=="__main__":
    main()

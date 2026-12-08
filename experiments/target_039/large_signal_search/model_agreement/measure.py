"""Disjoint, matched candidate contrasts with exact finite-population placebo expectations."""
import json
from pathlib import Path
import numpy as np
import polars as pl

from .library import DATA, HERE, WORK, MODELS, KEY

PERIODS=("fit","cal","early","late")
GROUPS={"tree_sequence":("catboost","hstu"),"tree_choice":("catboost","choice"),
        "sequence_choice":("hstu","choice"),"tree_sequence_choice":("catboost","hstu","choice"),
        "tree_sequence_sid":("catboost","hstu","sid_warm"),"tree_sequence_graph":("catboost","hstu","graph")}
COLLECTION={"all_pairs":(),**GROUPS,**{x:(x,) for x in MODELS}}


def paired(f, ids, b, category):
    off=np.r_[0,np.flatnonzero(np.diff(f))+1,len(f)]
    n=np.diff(off)
    g=np.repeat(np.arange(len(n)),n)
    order=np.lexsort((ids,-b,f))
    r=np.empty(len(f),"i4")
    r[order]=np.arange(len(f))-np.repeat(off[:-1],n)+1
    tie=(f[order][1:]==f[order][:-1]) & (b[order][1:]==b[order][:-1])
    eligible=np.ones(len(f),bool)
    eligible[order[:-1][tie]]=False
    eligible[order[1:][tie]]=False
    rows=np.flatnonzero(eligible)
    bucket=np.searchsorted([2,5,10,20,50,119],r)
    keys=np.column_stack((g[rows],category[rows],bucket[rows]))
    k=np.lexsort((r[rows],keys[:,2],keys[:,1],keys[:,0]))
    rows=rows[k]
    keys=keys[k]
    boundary=np.r_[0,np.flatnonzero(np.any(keys[1:]!=keys[:-1],axis=1))+1,len(keys)]
    up=[];down=[]
    for start,stop in zip(boundary[:-1],boundary[1:]):
        j=start
        while j+1<stop:
            a,c=rows[j:j+2]
            if r[c]-r[a]<=max(2,min(12,r[a]//10)):
                up.append(a);down.append(c);j+=2
            else:j+=1
    a,v=np.asarray(up),np.asarray(down)
    assert len(np.unique(np.r_[a,v]))==2*len(a)
    assert np.all(g[a]==g[v]) and np.all(category[a]==category[v]) and (r[v]>r[a]).all()
    return a,v,r,g,bucket,n,off


def stage(split,strict=False):
    t=pl.read_parquet(WORK/f"{split}.parquet")
    f,i,b=[t[k].to_numpy() for k in [*KEY,"public"]]
    if strict:b=t["r02_source"].to_numpy()
    atlas=Path("/tmp/avito-supervised-item-identity/trajectory-choice")/split
    category=np.load(atlas/"cat.npy")
    np.testing.assert_array_equal(np.load(atlas/"feed.npy"),f)
    np.testing.assert_array_equal(np.load(atlas/"item.npy"),i)
    a,v,r,g,bucket,n,off=paired(f,i,b,category)
    votes={}
    for x in MODELS:
        if x in t:
            pred=t[x].to_numpy()
            if strict and x=="graph":pred=np.minimum(pred,1)+(pred==3)
            ok=np.isfinite(pred[a])&np.isfinite(pred[v])
            votes[x]=np.where(ok,(pred[v]>pred[a]).astype("i1"),-1)
    gap=r[v]-r[a]
    diff=b[a]-b[v]
    calcs={"g":g[a],"a":a,"v":v,"r1":r[a],"r2":r[v],"cat":category[a],
           "size_bin":np.digitize(n[g[a]],[51,120]),"rank_bin":bucket[a],
           "gap_bin":np.digitize(gap,[2,3,6]),"margin":diff}
    features=pl.DataFrame({"feed_id":f[a],"upper_item":i[a],"lower_item":i[v],"upper_row":a,"lower_row":v,
                           **{k:calcs[k] for k in ("r1","r2","cat","size_bin","rank_bin","gap_bin","margin")},**votes})
    features.write_parquet(WORK/(f"{split}-strict-pairs.parquet" if strict else f"{split}-pairs.parquet"))
    return f,i,b,n,off,votes,calcs


def quant(summary):
    return [float(v) for v in summary]


def outcomes(b, y, f, i, off):
    n=np.diff(off)
    y=y.astype("i4")
    pos=np.add.reduceat(y,off[:-1])
    discount=1/np.log2(np.arange(n.max())+2.)
    ideal=np.r_[0,discount.cumsum()][pos]
    order=np.lexsort((i,y,-b,f))
    weight=discount[np.arange(len(y))-np.repeat(off[:-1],n)]
    u=np.add.reduceat(y[order]*weight,off[:-1])
    nd=np.divide(u,ideal,out=np.ones_like(u),where=ideal>0)
    return discount,ideal,nd


def matched(mask, need, z, nfeed):
    """Within each joint stratum, every row receives the same selection probability."""
    use=np.flatnonzero(mask)
    denom=np.bincount(z,minlength=z.max()+1)
    sel=np.bincount(z[use],minlength=len(denom))
    prob=sel[z]/denom[z]
    rng=np.random.default_rng(617281)
    original=np.argsort(z,kind="stable")
    permuted=np.lexsort((rng.random(len(z)),z))
    draw=permuted[mask[original]]
    gain,ceiling,wins,losses=need
    def vector(which):
        return {"delta":float(np.sum(gain[which])/nfeed),"ceiling":float(np.sum(ceiling[which])/nfeed),
                "fixed":int(wins[which].sum()),"spoiled":int(losses[which].sum())}
    real=vector(use)
    expected={k:float((prob*x).sum()/scale) for k,x,scale in (
        ("delta",gain,nfeed),("ceiling",ceiling,nfeed),("fixed",wins,1),("spoiled",losses,1))}
    assert len(draw)==len(use)
    return real,expected,vector(draw),int(np.sum(mask & (prob==1)))


def evaluate(partial=False,strict=False):
    f,i,b,n,off,votes,x=stage("val",strict=strict)
    d=np.load(DATA)
    for col,arr in (("f",f),("i",i),("off",off)):np.testing.assert_array_equal(d[col],arr)
    # Fix margins and support without labels.
    cuts=np.quantile(x["margin"][d["fit"][x["g"]]],[.25,.5,.75])
    strata=np.column_stack([x[s] for s in ("cat","size_bin","rank_bin","gap_bin")]+[np.digitize(x["margin"],cuts)])
    stages={}
    for w in PERIODS:
        feedmask=d[w];which=feedmask[x["g"]]
        _,z=np.unique(strata[which],axis=0,return_inverse=True)
        _,z_exact=np.unique(np.column_stack([strata[which],n[x["g"][which]]]),axis=0,return_inverse=True)
        _,z_feed=np.unique(np.column_stack([strata[which],x["g"][which]]),axis=0,return_inverse=True)
        stages[w]=(feedmask,which,z,z_exact,z_feed)
    y=d["y"].astype("i4")
    dc,ideal,base=outcomes(b,y,f,i,off)
    a,v=x["a"],x["v"];g=x["g"]
    gains= (dc[x["r1"]-1]-dc[x["r2"]-1])*(y[v]-y[a])/np.where(ideal[g]>0,ideal[g],1.)
    fixed=(y[a]==0)&(y[v]==1);spoiled=(y[a]==1)&(y[v]==0)
    need=(gains,np.maximum(gains,0),fixed,spoiled)
    report={"margin_cuts":quant(cuts),"waves":{},"primary_combinations":GROUPS}
    for w,(fm,mask,z,z_exact,z_feed) in stages.items():
        nf=int(fm.sum()); out={}
        for tag,components in COLLECTION.items():
            if any(k not in votes for k in components):continue
            if any((votes[k][mask]<0).any() for k in components):continue
            vote=np.ones(len(z),bool)
            for k in components:vote&=votes[k][mask]==1
            real,sham,draw,locked=matched(vote,[arr[mask] for arr in need],z,nf)
            pair=np.flatnonzero(mask)[vote]
            pos=int((y[a[pair]]+y[v[pair]]).sum())
            real["correct_share_on_one_positive"]=real["fixed"]/max(1,real["fixed"]+real["spoiled"])
            out[tag]={"pairs":len(pair),"covered_feeds":len(np.unique(g[pair])),"all_endpoint_positives":pos,
                      "locked_in_sham":locked,"real":real,"matched":sham,"one_shuffle":draw,
                      "excess_delta":real["delta"]-sham["delta"]}
            if tag in GROUPS:
                conditional={}
                for held_member in components:
                    support=np.ones(len(z),bool)
                    for actor in components:
                        if actor!=held_member:support&=votes[actor][mask]==1
                    condition=vote[support]
                    if len(condition):
                        _,local=np.unique(z[support],return_inverse=True)
                        _,exp,_,locked_c=matched(condition,[arr[mask][support] for arr in need],local,nf)
                        conditional[held_member]={"opportunities":int(support.sum()),"expected":exp,
                                                  "excess_delta":real["delta"]-exp["delta"],"locked_in_sham":locked_c}
                out[tag]["extra_vote_given_remaining_votes"]=conditional
                for label,stricter in (("exact_length",z_exact),("same_feed",z_feed)):
                    _,exp,_,locked_s=matched(vote,[arr[mask] for arr in need],stricter,nf)
                    out[tag][label]={"expected":exp,"excess_delta":real["delta"]-exp["delta"],"locked_in_sham":locked_s}
                new=b.copy()
                new[a[pair]]=b[v[pair]]
                new[v[pair]]=b[a[pair]]
                nd=outcomes(new,y,f,i,off)[2]
                np.testing.assert_allclose((nd[fm]-base[fm]).mean(),real["delta"],atol=1e-13,rtol=0)
        report["waves"][w]={"feeds":nf,"positives":int(y[np.repeat(fm,n)].sum()),"base_ndcg":float(base[fm].mean()),"groups":out}
    survivors={}
    for k in GROUPS:
        if partial and k not in report["waves"]["fit"]["groups"]:continue
        inc=[]
        for w in ("fit","cal"):
            row=report["waves"][w]["groups"][k]
            if row["real"]["fixed"]+row["real"]["spoiled"]<30:break
            inc.extend([row["real"]["delta"],row["excess_delta"]])
        if len(inc)==4 and min(inc)>0:survivors[k]=min(inc)
    report["early_eligible"]=survivors
    report["frozen"]=max(survivors,key=survivors.get) if survivors else None
    if strict:
        parent=json.loads((HERE/"results.json").read_text())
        # A strict gate can transfer its family choice only. All recipient pairs and dose stay as in the frozen Public protocol.
        # The graph vote uses a different, unlabeled tie between old-only and recent-only. Do not substitute it.
        chosen=report["frozen"]
        report["mapped_to_public"]=({w:parent["waves"][w]["groups"][chosen] for w in ("early","late")}
             if chosen and "graph" not in GROUPS[chosen] else None)
    ((HERE/"strict.json") if strict else (WORK/"partial.json") if partial else (HERE/"results.json")).write_text(json.dumps(report,indent=2)+"\n")
    for w,k in report["waves"].items():
        print(w,[(s,round(v["real"]["delta"],6),round(v["excess_delta"],6)) for s,v in k["groups"].items() if s in GROUPS],flush=True)
    print("frozen",report["frozen"],flush=True)


def test():
    f,i,b,n,off,votes,x=stage("test")
    score={}
    for tag,components in COLLECTION.items():
        if all(c in votes for c in components):
            ok=np.ones(len(x['g']),bool)
            for c in components:ok&=votes[c]==1
            score[tag]={"pairs":int(ok.sum()),"feeds":int(len(np.unique(x["g"][ok])))}
    close_votes=(votes["catboost"]==1)&(votes["hstu"]==1)&(x["rank_bin"]==1)
    localized={"tree_sequence_rank3_5":{"pairs":int(close_votes.sum()),"feeds":int(len(np.unique(x["g"][close_votes])))}}
    (HERE/"test-coverage.json").write_text(json.dumps({"rows":len(f),"feeds":len(n),"groups":score,"localized":localized},indent=2)+"\n")


if __name__=="__main__":
    import sys
    if "test" in sys.argv:test()
    else:evaluate(partial="--partial" in sys.argv,strict="--strict" in sys.argv)

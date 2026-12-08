"""Nonlinear replication with identical per-IDCG boosted experts and pooled control."""
import json
from pathlib import Path
from types import SimpleNamespace
import lightgbm as lgb
import numpy as np
import polars as pl
from ..fdx_pilot import blend, verify
from ..dec04_shift.rank import paired
from ..dec04_stack import scores
from .data import OUT
from .experts import counts, fit_gate, inputs, rank, softmax, setup_sizes, GATES, STRENGTHS, SCALES, FOLDS

ROUNDS=(18,48)
FAMILY="full"
DEST=OUT/"trees-full"


def train(x,n,y,g,selected,steps,tag):
    flags=selected
    rr=np.repeat(selected,n)
    xn=x[rr];nn=n[selected];yn=y[rr];k,idcg=counts(yn,nn)
    gate=fit_gate(g[flags],k,idcg)
    members=[]
    for name,q in (("pooled",np.ones(len(nn),bool)),("single",k==1),("multi",k>1)):
        subset=np.repeat(q,nn)
        off,group=setup_sizes(nn[q])
        kk=k[q];dcg=idcg[q]
        target=yn[subset]
        values=xn[subset]
        initial=values[:,0]
        first=[True]
        def objective(raw, dataset):
            if first[0]:
                if not np.allclose(raw,initial,atol=1e-6):raise ValueError("The training objective lost its anchor")
                first[0]=False
            e=np.exp(raw-np.maximum.reduceat(raw,off)[group])
            p=e/np.add.reduceat(e,off)[group]
            grad=(kk[group]*p-target)/dcg[group]
            hess=kk[group]*p*(1-p)/dcg[group]
            return grad,np.maximum(hess,1e-6)
        ds=lgb.Dataset(values,group=nn[q],label=target,init_score=initial,free_raw_data=True)
        model=lgb.train(dict(objective=objective,max_depth=3,num_leaves=7,min_data_in_leaf=280,min_sum_hessian_in_leaf=4,
                        learning_rate=.055,lambda_l2=14,feature_fraction=.95,num_threads=2,max_bin=63,force_col_wise=True,
                        deterministic=True,seed=42177,verbosity=-1),ds,num_boost_round=steps)
        model.save_model(DEST/f"{tag}-{name}.lgb")
        members.append(model)
    return gate,members


def predict(models,x,g,n,trees):
    gate,experts=models
    log=[x[:,0]+m.predict(x,num_iteration=trees,num_threads=2).astype("f") for m in experts]
    prior,ss,lin,tree=gate
    gates=dict(constant=np.full(len(n),prior,"f"),linear=lin.predict_proba(ss.transform(g))[:,1].astype("f"),
               tree=tree.predict(g,num_threads=2).astype("f"))
    return dict(anchor=x[:,0],pooled=np.log(softmax(log[0],n).clip(1e-25)),p1=softmax(log[1],n),pm=softmax(log[2],n),gates=gates)


def run():
    DEST.mkdir(exist_ok=True,parents=True)
    t,r,keys=blend.load_split(blend.FLAT,"val",scores.ALIGN["val"])
    labels=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),t,r,keys)
    y=labels["target"].to_numpy()
    n=t["M"].to_numpy();user=t["user_id"].to_numpy();masks=blend.wave_masks(t)
    tt,rt,tk=blend.load_split(blend.FLAT,"test",scores.ALIGN["test"]);nt=tt["M"].to_numpy()
    tu=tt["user_id"].to_numpy();ok=~np.isin(user,np.unique(tu[tu>0]))
    x,g=inputs(FAMILY,"val");xt,gt=inputs(FAMILY,"test")
    initial=masks["calibration"]&ok
    assert initial.sum()==7492
    forward=train(x,n,y,g,initial,max(ROUNDS),"forward")
    e=masks["early"];er=e[r];ne=n[e];et=t.filter(e);one=np.ones(e.sum(),bool)
    def score(p):return float(scores.pack(p,y[er],et,one).mean())
    early={i:predict(forward,x[er],g[e],ne,i) for i in ROUNDS}
    sgrid={(i,s):score(rank(pr,ne,s,"constant",0)) for i,pr in early.items() for s in SCALES}
    steps,scale=max(sgrid,key=sgrid.get)
    # Conditioned and pooled models use the same tree count and matched pooled recalibration.
    mgrid={(gate,w):score(rank(early[steps],ne,scale,gate,w)) for gate in GATES for w in STRENGTHS}
    gate,strength=max(mgrid,key=mgrid.get)
    options={"single":("constant",0.),"mixture":(gate,strength),"tree":("tree",1.)}
    print("tree selection",steps,scale,gate,strength,flush=True)
    pr=predict(forward,x,g,n,steps)
    fw={a:rank(pr,n,scale,*opt) for a,opt in options.items()}
    for a,v in fw.items():np.save(DEST/f"{a}-temporal-val.npy",v)
    group=np.where(user>0,user,-1-t["feed_id"].to_numpy().astype("i8"))
    fold=pl.Series(group).hash(seed=16713).to_numpy()%FOLDS
    oof={a:np.zeros(len(y),"f") for a in options}
    test={a:np.zeros(len(rt),"d") for a in options}
    for j in range(FOLDS):
        hold=(fold==j);rr=hold[r]
        model=train(x,n,y,g,ok & ~hold,steps,f"fold{j}")
        vo=predict(model,x[rr],g[hold],n[hold],steps);te=predict(model,xt,gt,nt,steps)
        for a,opt in options.items():
            oof[a][rr]=rank(vo,n[hold],scale,*opt)
            test[a]+=softmax(rank(te,nt,scale,*opt),nt)/FOLDS
        print("tree fold",j+1,flush=True)
    future={j:masks[j] for j in ("early","late","held")}
    report=dict(family=FAMILY,forward_fit_feeds=int(initial.sum()),folds=FOLDS,tree_count=steps,scale=scale,
                gate=gate,strength=strength,single_early_grid={str(k):v for k,v in sgrid.items()},
                mixture_early_grid={str(k):v for k,v in mgrid.items()},models={})
    for a in options:
        v=np.log(test[a].clip(1e-25)).astype("f")
        np.save(DEST/f"{a}-test.npy",v);np.save(DEST/f"{a}-oof-val.npy",oof[a])
        report["models"][a]=dict(temporal=scores.official_report(labels,fw[a],t,r,future)[0],
                       oof=scores.official_report(labels,oof[a],t,r,masks)[0],
                       test=blend.serialize_submission(DEST/f"{a}.parquet",v,tk,blend.TEMPLATE))
        if a!="single":
            report["models"][a]["vs_single_oof"]=paired(oof[a],oof["single"],y,t,masks)
            both=paired(fw[a],fw["single"],y,t,masks)
            report["models"][a]["vs_single_forward"]={key:both[key] for key in future}
    for p in (DEST/"results.json",Path(__file__).parent/"trees-full.json"):p.write_text(json.dumps(report,indent=2)+"\n")
    print("tree finished",[(k,v["oof"]["all"],v["temporal"]["late"]) for k,v in report["models"].items()],flush=True)


if __name__=="__main__":run()

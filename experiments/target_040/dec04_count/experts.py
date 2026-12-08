"""Fit count-conditional preferences and marginalize the unknown click count before ranking."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from ..dec04_stack import scores
from ..fdx_pilot import blend, verify
from ..dec04_shift.rank import paired
from .data import FAMILIES, OUT

GATES = ("constant", "linear", "tree")
SCALES = (0., .4, .75, 1., 1.4)
STRENGTHS = (0., .35, .7, 1.)
FOLDS = 4


def inputs(family,split):
    folder=OUT/split
    x=np.column_stack([np.load(folder/f"{family}-row.npy",mmap_mode="r"),
                       np.load(folder/"common.npy",mmap_mode="r")]).astype("f",copy=False)
    g=np.load(folder/f"{family}-gate.npy")
    # Keep the source's ordering even for exceptional scores beyond five standard deviations.
    table=pl.read_parquet(blend.FLAT/split/"feeds.parquet",columns=["M"])
    n=table["M"].to_numpy()
    off,group=setup_sizes(n)
    raw=np.load(str(FAMILIES[family][0]).format(split)).astype("d")
    centered=raw-(np.add.reduceat(raw,off)/n)[group]
    x[:,0]=centered/np.maximum(np.sqrt(np.add.reduceat(centered*centered,off)/n)[group],1e-8)
    return x,g


def setup_sizes(n):
    n=n.astype("i8")
    return np.cumsum(n)-n,np.repeat(np.arange(len(n)),n)


def counts(y,n):
    off,_=setup_sizes(n)
    k=np.add.reduceat(y,off).astype("i8")
    if np.min(k)<1:raise ValueError("This pipeline expects the competition's positive feeds")
    ideal=np.cumsum(1/np.log2(2+np.arange(int(k.max()))))
    return k,ideal[k-1]


def optimize(x,y,n,k,idcg,prior,penalty):
    off,group=setup_sizes(n)
    total=(k/idcg).sum()
    wm=(k/idcg/total).astype("f")
    signal=(y/idcg[group]/total).astype("f")
    moment=x.T@signal
    def objective(beta):
        b=beta.astype("f")
        logits=x@b
        high=np.maximum.reduceat(logits,off)
        centered=np.exp(logits-high[group])
        sums=np.add.reduceat(centered,off)
        expected=(wm/sums)[group]*centered
        diff=beta-prior
        loss=wm.astype("d")@(np.log(sums)+high).astype("d")-beta@moment+penalty*.5*(diff@diff)
        grad=(x.T@expected-moment).astype("d")+penalty*diff
        return float(loss),grad
    opt=minimize(objective,prior.astype("d"),jac=True,method="L-BFGS-B",
                 options=dict(maxiter=45,ftol=1e-10,gtol=4e-6,maxls=15))
    if not np.isfinite(opt.fun):raise ValueError("Nonfinite listwise optimum")
    return opt.x.astype("f"),dict(loss=float(opt.fun),steps=int(opt.nit),grad_inf=float(np.max(np.abs(opt.jac))))


def fit_gate(gate_features,k,idcg):
    # Conditional total NDCG gain is k/IDCG(k), so the posterior for mixing normalized
    # per-item distributions must use that mass, not the unweighted multiclick prevalence.
    weights=k/idcg
    target=k>1
    prior_p=float(np.average(target,weights=weights))
    scaler=StandardScaler().fit(gate_features)
    lin=LogisticRegression(C=.018,max_iter=180,solver="lbfgs")
    lin.fit(scaler.transform(gate_features),target,sample_weight=weights)
    ds=lgb.Dataset(gate_features,label=target,weight=weights)
    tree=lgb.train(dict(objective="binary",num_leaves=7,max_depth=3,min_data_in_leaf=140,lambda_l2=15,
                    max_bin=47,learning_rate=.045,num_threads=2,deterministic=True,force_col_wise=True,verbosity=-1,seed=9192),ds,80)
    return prior_p,scaler,lin,tree


def fit_model(x,g,y,n,which):
    ids=np.flatnonzero(which)
    keep=np.repeat(which,n)
    xx=x[keep];yy=y[keep];nn=n[ids]
    k,idcg=counts(yy,nn)
    prior=np.zeros(xx.shape[1],"f");prior[0]=.78
    base,info=optimize(xx,yy,nn,k,idcg,prior,.028)
    coef=[base];audit=dict(pooled=info)
    for name,q in (("one",k==1),("many",k>1)):
        rows=np.repeat(q,nn)
        b,rep=optimize(xx[rows],yy[rows],nn[q],k[q],idcg[q],base,.09)
        coef.append(b);audit[name]=rep
    prior_p,scaler,lin,tree=fit_gate(g[ids],k,idcg)
    target=k>1
    audit.update(training_feeds=len(ids),multiclick_feeds=int(target.sum()),multiclick_prior=float(target.mean()),
                 weighted_prior=prior_p,weights=[b.tolist() for b in coef])
    return np.asarray(coef),prior_p,scaler,lin,tree,audit


def softmax(z,n):
    off,group=setup_sizes(n)
    e=np.exp(z-np.maximum.reduceat(z,off)[group])
    return e/np.add.reduceat(e,off)[group]


def predict(model,x,g,n):
    beta,prior,ss,lin,tree,_=model
    logits=x@beta.T
    pooled=np.log(softmax(logits[:,0],n).clip(1e-25))
    single=softmax(logits[:,1],n);multi=softmax(logits[:,2],n)
    gates=dict(constant=np.full(len(n),prior,"f"),linear=lin.predict_proba(ss.transform(g))[:,1].astype("f"),
               tree=tree.predict(g,num_threads=2).astype("f"))
    return dict(anchor=x[:,0],pooled=pooled,p1=single,pm=multi,gates=gates)


def rank(pred,n,scale,gate,strength):
    pooled=pred["pooled"]
    # The adjustment from the two expert distributions remains measurable when the
    # early wave prefers the frozen anchor to the pooled (single-expert) recalibration.
    score=(1-scale)*pred["anchor"]+scale*pooled
    if strength:
        pi=np.repeat(pred["gates"][gate],n)
        marginal=(1-pi)*pred["p1"]+pi*pred["pm"]
        score=score+strength*(np.log(marginal.clip(1e-25))-pooled)
    # Additive feed constants disappear under ranking.
    return score.astype("f")


def save_report(path, data):
    path.write_text(json.dumps(data,indent=2)+"\n")


def run(family):
    dest=OUT/family;dest.mkdir(exist_ok=True,parents=True)
    table,r,keys=blend.load_split(blend.FLAT,"val",scores.ALIGN["val"])
    labels=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),table,r,keys)
    y=labels["target"].to_numpy()
    n=table["M"].to_numpy();user=table["user_id"].to_numpy()
    test,rt,test_keys=blend.load_split(blend.FLAT,"test",scores.ALIGN["test"])
    nt=test["M"].to_numpy()
    users_test=test["user_id"].to_numpy()
    allowed=~np.isin(user,np.unique(users_test[users_test>0]))
    masks=blend.wave_masks(table)
    training=masks["calibration"]&allowed
    if training.sum()!=7492:raise ValueError("Unexpected forward calibration count")
    e=masks["early"];er=e[r];ne=n[e]
    early_table=table.filter(e);all_early=np.ones(e.sum(),bool)
    def score(p):
        return float(scores.pack(p,y[er],early_table,all_early).mean())
    x,g=inputs(family,"val")
    forward=fit_model(x,g,y,n,training)
    pe=predict(forward,x[er],g[e],ne)
    single_grid={s:score(rank(pe,ne,s,"constant",0)) for s in SCALES}
    scale=max(single_grid,key=single_grid.get)
    mix_grid={(gate,w):score(rank(pe,ne,scale,gate,w)) for gate in GATES for w in STRENGTHS}
    gate,strength=max(mix_grid,key=mix_grid.get)
    choices={"single":("constant",0.),"mixture":(gate,strength),"fixed_gated":("tree",1.),"constant_experts":("constant",1.)}
    print(family,"forward choice",scale,gate,strength,single_grid,mix_grid[gate,strength],flush=True)
    vm=predict(forward,x,g,n)
    fval={name:rank(vm,n,scale,gg,w) for name,(gg,w) in choices.items()}
    for name,z in fval.items():np.save(dest/f"{name}-temporal-val.npy",z)
    local={"early":e,"late":masks["late"],"held":masks["held"]}
    official=lambda v,mm: scores.official_report(labels,v,table,r,mm)[0]
    temporal={name:official(z,local) for name,z in fval.items()}
    temporal["source"]=official(vm["anchor"],local)
    # The all-val OOF recipe is separate from the forward evaluation; each buyer receives
    # predictions from a model whose rank and count heads both excluded the entire buyer.
    group=np.where(user>0,user,-1-table["feed_id"].to_numpy().astype("i8"))
    fold=pl.Series(group).hash(seed=16713).to_numpy()%FOLDS
    oof={name:np.zeros(len(y),"f") for name in choices}
    gate_oof={nm:np.zeros(len(n),"f") for nm in GATES}
    models=[];fits=[];assignments=np.zeros(len(n),"u1")
    for j in range(FOLDS):
        hold=fold==j
        subset=allowed & ~hold
        trbuyers=np.unique(user[subset & (user>0)])
        if np.isin(user[hold & (user>0)],trbuyers).any():raise ValueError("Fold buyer overlap")
        m=fit_model(x,g,y,n,subset);models.append(m);fits.append(m[-1])
        rr=hold[r]; pp=predict(m,x[rr],g[hold],n[hold])
        for name,(gg,w) in choices.items():oof[name][rr]=rank(pp,n[hold],scale,gg,w)
        for gg in GATES:gate_oof[gg][hold]=pp["gates"][gg]
        assignments[hold]+=1
        print(family,"fold",j+1,flush=True)
    if np.any(assignments!=1):raise ValueError("Incomplete OOF roster")
    k,idcg=counts(y,n)
    def gate_report(prob,sel):
        t=(k[sel]>1).astype("f");w=k[sel]/idcg[sel]
        return dict(multiclick_accuracy_auc=float(roc_auc_score(t,prob[sel])),weighted_brier=float(np.average((t-prob[sel])**2,weights=w)),
                    empirical_mass_prior=float(np.average(t,weights=w)),predicted_mass_prior=float(np.average(prob[sel],weights=w)))
    by_count={name:{gname:official(z,{gname:mask})[gname] for gname,mask in (("one",k==1),("many",k>1))}
              for name,z in oof.items()}
    compare={nm:paired(z,oof["single"],y,table,masks) for nm,z in oof.items() if nm!="single"}
    temporal_compare={nm:{w:s for w,s in paired(z,fval["single"],y,table,masks).items() if w in local}
                      for nm,z in fval.items() if nm!="single"}
    metrics={nm:official(z,masks) for nm,z in oof.items()}
    metrics["source"]=official(vm["anchor"],masks)
    for name,z in oof.items():np.save(dest/f"{name}-oof-val.npy",z)
    for gname,prob in gate_oof.items():np.save(dest/f"{gname}-gate-oof-val.npy",prob)
    meta=dict(family=family,input_audit=json.loads((OUT/"val"/f"{family}.json").read_text()),
              forward_fit=int(training.sum()),fold_sizes=[int((fold==j).sum()) for j in range(FOLDS)],oof_allowed=int(allowed.sum()),
              score_scale=scale,gate=gate,strength=strength,single_early_grid=single_grid,
              mixture_early_grid={str(key):v for key,v in mix_grid.items()},forward=temporal,oof=metrics,
              oof_by_clicks=by_count,vs_single_oof=compare,vs_single_forward=temporal_compare,
              conditional_vs_constant_oof=paired(oof["fixed_gated"],oof["constant_experts"],y,table,masks),
              conditional_vs_constant_forward={w:s for w,s in paired(fval["fixed_gated"],fval["constant_experts"],y,table,masks).items() if w in local},
              gate_oof={gg:gate_report(v,masks["all"]) for gg,v in gate_oof.items()},
              gate_forward_late={gg:gate_report(v,masks["late"]) for gg,v in vm["gates"].items()},
              forward_model=forward[-1],fold_fits=fits)
    del x,g,vm,fval,oof
    tx,tg=inputs(family,"test")
    tf=predict(forward,tx,tg,nt)
    for nm in ("single","mixture","fixed_gated"):
        gg,w=choices[nm]
        v=rank(tf,nt,scale,gg,w)
        np.save(dest/f"{nm}-temporal-test.npy",v)
    # Using the mean normalized class probability keeps fold-level confidence scales aligned.
    held_test={name:np.zeros(len(rt),"f8") for name in ("single","mixture","fixed_gated","constant_experts")}
    for m in models:
        pp=predict(m,tx,tg,nt)
        for name in held_test:
            gg,w=choices[name];v=rank(pp,nt,scale,gg,w)
            held_test[name]+=softmax(v,nt)/FOLDS
    meta["test"]={}
    for name,p in held_test.items():
        v=np.log(p.clip(1e-25)).astype("f")
        np.save(dest/f"{name}-test.npy",v)
        if name in ("single","mixture","fixed_gated"):
            meta["test"][name]=blend.serialize_submission(dest/f"{name}-submission.parquet",v,test_keys,blend.TEMPLATE)
    for path in (dest/"results.json",Path(__file__).parent/f"{family}.json"):save_report(path,meta)
    print(family,"complete",temporal["single"]["late"],temporal["mixture"]["late"],metrics["single"]["all"],metrics["mixture"]["all"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("family",choices=FAMILIES);run(p.parse_args().family)

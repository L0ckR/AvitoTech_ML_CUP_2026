"""Measure standalone conditional rankers without attenuation against a source model."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import polars as pl
from ..fdx_pilot import blend, verify
from ..dec04_stack import scores
from ..dec04_shift.rank import paired
from .data import FAMILIES, OUT
from .experts import inputs, counts, fit_gate, predict, rank, softmax, GATES, STRENGTHS, FOLDS


def run(family):
    dest=OUT/family
    main=json.loads((dest/"results.json").read_text())
    t,r,keys=blend.load_split(blend.FLAT,"val",scores.ALIGN["val"])
    labels=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),t,r,keys)
    y=labels["target"].to_numpy()
    n=t["M"].to_numpy();user=t["user_id"].to_numpy();masks=blend.wave_masks(t)
    tt,rt,tk=blend.load_split(blend.FLAT,"test",scores.ALIGN["test"]);nt=tt["M"].to_numpy()
    tu=tt["user_id"].to_numpy()
    ok=~np.isin(user,np.unique(tu[tu>0]))
    k,idcg=counts(y,n)
    xv,gv=inputs(family,"val")
    xt,gt=inputs(family,"test")
    def model(audit,within):
        return (np.asarray(audit["weights"],"f"),*fit_gate(gv[within],k[within],idcg[within]),audit)
    early=masks["early"]; er=early[r]; local={k:masks[k] for k in ("early","late","held")}
    initial=model(main["forward_model"],masks["calibration"]&ok)
    pe=predict(initial,xv[er],gv[early],n[early])
    grid={(g,w):float(scores.pack(rank(pe,n[early],1.,g,w),y[er],t.filter(early),np.ones(early.sum(),bool)).mean())
          for g in GATES for w in STRENGTHS}
    gate,strength=max(grid,key=grid.get)
    options={"single":("constant",0.),"mixture":(gate,strength),"tree":("tree",1.)}
    pe=predict(initial,xv,gv,n)
    fw={a:rank(pe,n,1.,*opt) for a,opt in options.items()}
    fwm={a:scores.official_report(labels,v,t,r,local)[0] for a,v in fw.items()}
    fwp={a:{n:st for n,st in paired(v,fw["single"],y,t,masks).items() if n in local} for a,v in fw.items() if a!="single"}
    group=np.where(user>0,user,-1-t["feed_id"].to_numpy().astype("i8"))
    fold=pl.Series(group).hash(seed=16713).to_numpy()%FOLDS
    oof={a:np.zeros(len(y),"f") for a in options}
    test={a:np.zeros(len(rt),"d") for a in options}
    for j in range(FOLDS):
        held=(fold==j); rr=held[r]; valid=ok & ~held
        arm=model(main["fold_fits"][j],valid)
        vp=predict(arm,xv[rr],gv[held],n[held])
        tp=predict(arm,xt,gt,nt)
        for a,opt in options.items():
            oof[a][rr]=rank(vp,n[held],1.,*opt)
            test[a]+=softmax(rank(tp,nt,1.,*opt),nt)/FOLDS
    metrics={a:scores.official_report(labels,v,t,r,masks)[0] for a,v in oof.items()}
    pairs={a:paired(v,oof["single"],y,t,masks) for a,v in oof.items() if a!="single"}
    files={}
    for a in ("single","mixture"):
        np.save(dest/f"pure-{a}-oof-val.npy",oof[a])
        np.save(dest/f"pure-{a}-temporal-val.npy",fw[a])
        v=np.log(test[a].clip(1e-25)).astype("f")
        np.save(dest/f"pure-{a}-test.npy",v)
        files[a]=blend.serialize_submission(dest/f"pure-{a}.parquet",v,tk,blend.TEMPLATE)
    out=dict(early_grid={str(k):v for k,v in grid.items()},choice=[gate,strength],temporal=fwm,temporal_pairs=fwp,oof=metrics,oof_pairs=pairs,test=files)
    for p in (dest/"pure.json",Path(__file__).parent/f"pure-{family}.json"):p.write_text(json.dumps(out,indent=2)+"\n")
    print("pure",family,gate,strength,fwm["single"]["late"],fwm["mixture"]["late"],metrics["single"]["all"],metrics["mixture"]["all"],flush=True)


if __name__=="__main__":
    for name in FAMILIES:run(name)

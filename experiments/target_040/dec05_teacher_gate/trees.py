"""Fit a LambdaMART residual to four out-of-buyer native rankers using earlier source clicks."""
import gc
import json

import lightgbm as lgb
import numpy as np
from avito_ranker.data.flatten import read_feeds, read_flat, rows_of_feeds
from avito_ranker.features.names import FEED_CONTEXT_INPUTS
from avito_ranker.features.store import load_input

from ..dec04_bounded_features.covis import NAMES, OUT as COVIS
from ..dec04_readout.ridge import score, zscore
from ..dec04_stack import scores
from ..dec05_global_panel.train import CONFIG, ROUNDS
from ..dec05_history_choice.evaluate import teacher_members
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_views.evaluate import ANCHOR,SOURCE
from ..fdx_pilot import blend
from .fit import DEST,NATIVE_IDS,source
from .offset_pool import exposure

OUT=DEST/"native-trees"


def matrix(split,table,raw):
    n=table["M"].to_numpy().astype("i8")
    meta=read_feeds(split)
    feed=meta["feed_id"].to_numpy()
    order=np.argsort(feed)
    ids=order[np.searchsorted(feed[order],table["feed_id"].to_numpy())]
    np.testing.assert_array_equal(feed[ids],table["feed_id"].to_numpy())
    np.testing.assert_array_equal(meta["M"].to_numpy()[ids],n)
    rows=rows_of_feeds(meta["cand_off"].to_numpy()[ids],n)
    with np.load(COVIS/f"{split}-roster.npz") as p:
        i=np.searchsorted(p["ids"],ids)
        np.testing.assert_array_equal(p["ids"][i],ids)
        np.testing.assert_array_equal(p["off"][i+1]-p["off"][i],n)
        cr=rows_of_feeds(p["off"][i],n)
    common=[f"f{k}" for k in range(1,6)]+["category","slate_size","history_size",*FEED_CONTEXT_INPUTS,*NAMES]
    names=[*common,*[f"native_{k}" for k in NATIVE_IDS]]
    x=np.empty((len(rows),len(names)),"f4")
    for j in range(5):x[:,j]=read_flat(split,f"cand_f{j+1}")[rows]
    x[:,5]=read_flat(split,"cand_category_id")[rows]
    x[:,6]=np.repeat(n,n)
    x[:,7]=np.repeat(table["H"].to_numpy(),n)
    for j,col in enumerate(FEED_CONTEXT_INPUTS,8):
        x[:,j]=load_input(split,col)[rows]
    j=8+len(FEED_CONTEXT_INPUTS)
    np.log1p(np.load(COVIS/f"{split}.npy",mmap_mode="r")[cr],out=x[:,j:j+len(NAMES)])
    for j,k in enumerate(NATIVE_IDS,len(common)):
        x[:,j]=zscore(raw[k],n)
    x[np.isinf(x)]=np.nan
    base=x[:,len(common):].mean(axis=1)
    if not np.isfinite(base).all():raise ValueError("Nonfinite native source forecasts")
    return x,n,base,names,rows


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    table,raw,y,role,prob,canonical=source()
    x,n,base,names,source_rows=matrix("train",table,raw)
    np.testing.assert_array_equal(read_flat("train","cand_target")[source_rows],y)
    off=n.cumsum()-n
    g=np.repeat(np.arange(len(n)),n)
    fix=exposure(table,role,prob,n,off,g)
    use=(role==0)
    hold=(role==1)
    u=table["user_id"].to_numpy()
    if np.isin(u[use & (u>0)],u[hold]).any():raise ValueError("Source buyer crosses periods")
    result={"parameters":CONFIG,"rounds":ROUNDS,"columns":names,"source_split":canonical["split"],
            "fit":int(use.sum()),"held":int(hold.sum()),"source_control":{},"transfer_weight":.125}
    trees={}
    # Both trees receive exactly the same raw inputs, including the four held-out scores.
    # Their only training difference is the frozen native-score offset.
    rows=use[g]
    ds=lgb.Dataset(x[rows],label=y[rows],group=n[use],feature_name=names,free_raw_data=False)
    for a,initial in (("plain",fix),("residual",fix+base)):
        path=OUT/f"{a}.lgb"
        ds.set_init_score(initial[rows])
        m=lgb.train(CONFIG,ds,num_boost_round=ROUNDS)
        if m.current_iteration()!=ROUNDS:raise ValueError("Missing trees")
        tmp=path.with_suffix(".pending")
        m.save_model(tmp)
        tmp.replace(path)
        trees[a]=m
        h=hold[g]
        pred=m.predict(x[h],num_threads=2)
        if a=="residual":pred+=base[h]
        per=score(n[hold],y[h],pred)
        result["source_control"][a]={"all":float(per.mean()),"high_exploration":float(per[prob[hold]>=.8].mean())}
        print("Source",a,result["source_control"][a],flush=True)
    del x,ds,fix,raw
    gc.collect()
    v,g,labels,t,kt,masks,_=split_data()
    u,f,y=v["user_id"].to_numpy(),v["feed_id"].to_numpy(),labels["target"].to_numpy()
    for split,table in (("val",v),("test",t)):
        x,n,base,fields,rows=matrix(split,table,teacher_members(split))
        if fields!=names:raise ValueError("Changing input columns")
        np.testing.assert_array_equal(rows,np.arange(len(rows)))
        p=trees["plain"].predict(x,num_threads=2).astype("f4")
        r=base+trees["residual"].predict(x,num_threads=2).astype("f4")
        core=zscore(base,n)
        values={"native":core,"plain":p,"residual":r,"simple_mean":.5*(core+zscore(p,n))}
        for mode in (("oof","temporal") if split=="val" else ("test",)):
            inc=.875*zscore(np.load(ANCHOR/f"{mode}.npy"),n)+.125*zscore(zscore(np.load(SOURCE/f"early-{split}.npy"),n),n)
            final=inc+.125*(zscore(r,n)-core)
            if split=="test":
                result["submission"]=blend.serialize_submission(OUT/"submission.parquet",final,kt,blend.TEMPLATE)
                break
            sel=masks["all" if mode=="oof" else "late"]
            arr={**values,"fixed":final,"anchor":inc}
            pv={k:score(n,y,a)[sel] for k,a in arr.items()}
            vals={}
            for k,a in arr.items():
                obs,sig=scores.official_report(labels,a,v,g,{"held":sel})
                np.testing.assert_allclose(obs["held"],pv[k].mean(),atol=2e-10,rtol=0)
                vals[k]=obs["held"]
            for a,b in (("residual","native"),("residual","simple_mean"),("fixed","anchor")):
                vals[a+"_minus_"+b]=blend.pair(pv[a],pv[b],u[sel],f[sel])
            result[mode],result["organizer"]=vals,sig
    (OUT/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result["oof"],result["temporal"],flush=True)


if __name__=="__main__":
    main()

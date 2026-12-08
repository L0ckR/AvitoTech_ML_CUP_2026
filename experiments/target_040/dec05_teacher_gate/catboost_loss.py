"""Fit symmetric residual trees with three ranking objectives on the same unseen-native source panel."""
import argparse
import json

import lightgbm as lgb
import numpy as np
from catboost import CatBoostRanker, Pool

from ..dec04_readout.ridge import digest, score, zscore
from ..dec04_stack import scores
from ..dec05_history_choice.evaluate import teacher_members
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_views.evaluate import ANCHOR,SOURCE
from ..fdx_pilot import blend
from .fit import source
from .offset_pool import exposure
from .trees import OUT,matrix

DEST=OUT/"symmetric-ranking"
ROUNDS=80
OPTIONS={"softmax":"QuerySoftMax","yeti":"YetiRank:mode=NDCG;permutations=3","stochastic":"StochasticRank:metric=NDCG;num_estimations=3"}


def train(dest,pilot):
    tab,members,y,role,prob,original=source()
    x,n,native,names,rows=matrix("train",tab,members)
    del members
    g=np.repeat(np.arange(len(n)),n)
    left,later=role==0,role==1
    offset=exposure(tab,role,prob,n,n.cumsum()-n,g)
    if left.sum()!=42429 or later.sum()!=22972:
        raise ValueError("Unexpected source split")
    if pilot:
        sample=np.random.default_rng(815357).choice(np.flatnonzero(left),4096,replace=False)
        left=np.isin(np.arange(len(n)),sample)
    train_rows,held_rows=left[g],later[g]
    dataset=Pool(x[train_rows],y[train_rows],baseline=(native+offset)[train_rows],
                 group_id=g[train_rows],feature_names=names,thread_count=3)
    held=x[held_rows]
    del x,offset
    old=lgb.Booster(model_file=str(OUT/"residual.lgb"))
    trees={}
    base=native[held_rows]
    held_y=y[held_rows]
    book={"source_split":original["split"],"source_held":{},"params":{},"sha":{},"transfer_weight":.125}
    pred_old=base+old.predict(held,num_threads=2).astype("f4")
    book["source_held"]["existing"]=float(score(n[later],held_y,pred_old).mean())
    rounds=24 if pilot else ROUNDS
    arms=("yeti","stochastic") if pilot else ("softmax","yeti")
    book.update(fit=int(left.sum()),rounds=rounds,source_arms=list(arms))
    for arm in arms:
        loss=OPTIONS[arm]
        path=dest/f"{arm}.cbm"
        params=dict(loss_function=loss,iterations=rounds,depth=7,learning_rate=.07,random_seed=34112,
                    bootstrap_type="No",border_count=63,random_strength=0.,l2_leaf_reg=6.,thread_count=3,
                    allow_writing_files=False,verbose=20)
        if path.is_file():
            model=CatBoostRanker().load_model(path)
        else:
            model=CatBoostRanker(**params).fit(dataset)
            pending=path.with_suffix(".pending")
            model.save_model(pending)
            pending.replace(path)
        if model.tree_count_!=rounds or model.feature_names_!=names:
            raise ValueError("Unexpected ranking model")
        pred=base+model.predict(held,thread_count=3).astype("f4")
        book["source_held"][arm]=float(score(n[later],held_y,pred).mean())
        book["params"][arm]=params
        book["sha"][arm]=digest(path)
        trees[arm]=model
        print("Source control",arm,book["source_held"][arm],flush=True)
    book["selected"]=max(arms,key=book["source_held"].get)
    return trees,old,book


def main(pilot=False):
    dest=DEST/"stochastic-pilot" if pilot else DEST
    dest.mkdir(exist_ok=True,parents=True)
    trees,old,rep=train(dest,pilot)
    (dest/"selection.json").write_text(json.dumps(rep,indent=2)+"\n")
    v,g,labels,t,kt,masks,_=split_data()
    u,f,y=v["user_id"].to_numpy(),v["feed_id"].to_numpy(),labels["target"].to_numpy()
    prior=json.loads((OUT/"verified/receipt.json").read_text())
    for split,tab in (("val",v),("test",t)):
        x,n,native,fields,rows=matrix(split,tab,teacher_members(split))
        if old.feature_name()!=fields or prior["model_sha"]!=digest(OUT/"residual.lgb"):
            raise ValueError("Unexpected existing tree")
        predictions={a:native+m.predict(x,thread_count=3).astype("f4") for a,m in trees.items()}
        predictions["existing"]=native+old.predict(x,num_threads=2).astype("f4")
        del x
        original=zscore(zscore(np.load(SOURCE/f"early-{split}.npy"),n),n)
        for mode in (("oof","temporal") if split=="val" else ("test",)):
            shared=.875*zscore(np.load(ANCHOR/f"{mode}.npy"),n)+.125*original
            vals={a:shared+.125*(zscore(p,n)-zscore(native,n)) for a,p in predictions.items()}
            key=rep["selected"]
            if mode=="test":
                rep["submission"]=blend.serialize_submission(dest/"submission.parquet",vals[key],kt,blend.TEMPLATE)
                break
            mask=masks["all" if mode=="oof" else "late"]
            all_scores={**vals,**{"solo_"+a:p for a,p in predictions.items()}}
            per={k:score(n,y,b)[mask] for k,b in all_scores.items()}
            met={}
            for k,b in all_scores.items():
                obs,sig=scores.official_report(labels,b,v,g,{"held":mask})
                np.testing.assert_allclose(obs["held"],per[k].mean(),rtol=0,atol=2e-10)
                met[k]=obs["held"]
            np.testing.assert_allclose(met["existing"],prior[mode]["ndcg"],rtol=0,atol=2e-10)
            met["selected_minus_existing"]=blend.pair(per[key],per["existing"],u[mask],f[mask])
            rep[mode],rep["organizer"]=met,sig
    out=dest/"results.json"
    if out.exists() and json.loads(out.read_text())!=rep:
        raise ValueError("Different rebuilt submission or metrics")
    out.write_text(json.dumps(rep,indent=2,allow_nan=False)+"\n")
    print(rep["oof"],rep["temporal"],rep["submission"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stochastic-pilot",action="store_true")
    main(parser.parse_args().stochastic_pilot)

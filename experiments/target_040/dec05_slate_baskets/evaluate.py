"""Cross-fit corrections for exact within-slate historical co-engagement, with matched source and permutation controls."""
import argparse
import json

import lightgbm as lgb
import numpy as np
from avito_ranker.data.flatten import read_flat

from ..dec04_readout import ridge
from ..dec04_stack import scores
from ..dec05_gradient.select import buyer_fold
from ..dec05_history_choice.evaluate import teacher_members
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_expand.checkpoint import STUDENT
from ..dec05_student_views.evaluate import ANCHOR,SOURCE
from ..dec05_teacher_gate.trees import matrix,OUT as TREE
from ..fdx_pilot import blend
from ..fdx_pilot.adapt import temporal_split
from .features import OUT


def design(split,n,arm,control):
    area = OUT/"all-donors" if arm=="all" else OUT
    if arm.startswith("latent"):
        area = OUT/"latent"
    x=np.load(area/f"{arm}-{split}.npy")
    if control=="counts":
        x=x[:,:1]
    elif control=="shuffle":
        cats=read_flat(split,"cand_category_id")
        g=np.repeat(np.arange(len(n)),n)
        buckets=np.digitize(x[:,0],np.log1p([0,2,8,32,128]))
        rng=np.random.default_rng(116103)
        order=np.lexsort((np.arange(len(g)),buckets,cats,g))
        perm=np.lexsort((rng.random(len(g)),buckets,cats,g))
        x[order,1:]=x[perm,1:]
    return np.ascontiguousarray(np.column_stack([ridge.zscore(a,n).clip(-5,5) for a in x.T]))


def main(all_donors=False,latent=False):
    dest=OUT/"all-donors" if all_donors else OUT
    if latent: dest=OUT/"latent"
    v,g,labels,t,kt,masks,_=split_data()
    n,nt=v["M"].to_numpy(),t["M"].to_numpy()
    u,f,y=v["user_id"].to_numpy(),v["feed_id"].to_numpy(),labels["target"].to_numpy()
    tu=t["user_id"].to_numpy()
    known_test=tu[tu>0]
    permitted=~np.isin(u,known_test)
    fold=buyer_fold(u,f,5)
    _,forward,_=temporal_split()
    train_mask=np.zeros(len(v),bool);train_mask[forward]=True
    if len(forward)!=7492 or np.any(~permitted[forward]):
        raise ValueError("Wrong chronological or buyer provenance")
    base,ztest=(np.load(STUDENT/f"source-{s}.npy") for s in ("val","test"))
    rep={"features":json.loads((dest/"features.json").read_text()),"labels":"buyer crossfit or earlier 7492 only",
         "ridge":1.0,"max_fisher_norm":.20,"transfer":.125,"arms":{}}
    true="all_all" if all_donors else "targeted_all"
    if latent: true="latent_all"
    variants={}
    test_forecast=None
    cases=(("uniform","counts"),("uniform","all"),("targeted","counts"),("targeted","shuffle"),("targeted","all"))
    if all_donors:
        cases=(("targeted","all"),("all","counts"),("all","shuffle"),("all","all"))
    if latent:
        cases=(("all","all"),("latent","counts"),("latent_placebo","all"),("latent","all"))
    for arm,control in cases:
        tag=arm+"_"+control
        x=design("val",n,arm,control)
        d=x.shape[1]
        def coefficients(mask):
            stats=ridge.fisher(x,base,y,n,mask)
            return ridge.fit(stats,d,1.,trust=.20)
        early_w=coefficients(train_mask)
        forward_s=base+x@early_w
        oof=np.empty_like(base)
        for k in range(5):
            fit=permitted & (fold!=k)
            if np.isin(u[fit & (u>0)],u[fold==k]).any():raise ValueError("Buyer crosses folds")
            rows=fold[g]==k
            oof[rows]=base[rows]+x[rows]@coefficients(fit)
        variants[tag]={"oof":oof,"temporal":forward_s}
        rep["arms"][tag]={"early_coefficients":early_w.tolist()}
        if tag==true:
            final_w=coefficients(permitted)
            test_forecast=ztest+design("test",nt,arm,control)@final_w
            rep["arms"][tag]["test_coefficients"]=final_w.tolist()
    tree=lgb.Booster(model_file=str(TREE/"residual.lgb"))
    for split,tab in (("val",v),("test",t)):
        x,nn,native,fields,_=matrix(split,tab,teacher_members(split))
        assert fields==tree.feature_name()
        delta=ridge.zscore(native+tree.predict(x,num_threads=2).astype("f4"),nn)-ridge.zscore(native,nn)
        del x
        b=base if split=="val" else ztest
        first=ridge.zscore(ridge.zscore(b,nn),nn)
        for mode in (("oof","temporal") if split=="val" else ("test",)):
            inc=.875*ridge.zscore(np.load(ANCHOR/f"{mode}.npy"),nn)+.125*first+.125*delta
            alt=variants[true][mode] if split=="val" else test_forecast
            fixed=inc+.125*(ridge.zscore(alt,nn)-ridge.zscore(b,nn))
            if mode=="test":
                rep["submission"]=blend.serialize_submission(dest/"submission.parquet",fixed,kt,blend.TEMPLATE)
                break
            mask=masks["all" if mode=="oof" else "late"]
            all_scores={**{k:p[mode] for k,p in variants.items()},"raw":b,"anchor":inc,"fixed":fixed}
            per={k:ridge.score(nn,y,p)[mask] for k,p in all_scores.items()}
            met={}
            for k,p in all_scores.items():
                obs,sig=scores.official_report(labels,p,v,g,{"held":mask})
                np.testing.assert_allclose(obs["held"],per[k].mean(),rtol=0,atol=2e-10)
                met[k]=obs["held"]
            comparators=("all_counts","all_shuffle","targeted_all") if all_donors else ("targeted_counts","targeted_shuffle","uniform_all")
            if latent: comparators=("latent_counts","latent_placebo_all","all_all")
            for a,c in [*((true,c) for c in comparators),("fixed","anchor")]:
                met[a+"_minus_"+c]=blend.pair(per[a],per[c],u[mask],f[mask])
            expected=json.loads((OUT.parent/"dec05_student_expand/source-checkpoints/results.json").read_text())
            np.testing.assert_allclose(met["anchor"],expected[mode]["source"],rtol=0,atol=2e-10)
            rep[mode],rep["organizer"]=met,sig
    out=dest/"results.json"
    if out.exists() and json.loads(out.read_text())!=rep:raise ValueError("Different rebuilt result")
    out.write_text(json.dumps(rep,indent=2,allow_nan=False)+"\n")
    print(rep["oof"],rep["temporal"],rep["submission"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-donors",action="store_true")
    parser.add_argument("--latent",action="store_true")
    args=parser.parse_args()
    main(args.all_donors,args.latent)

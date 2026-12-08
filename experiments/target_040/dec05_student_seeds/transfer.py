"""Measure the second seed or six trajectory features at a fixed student share in the bounded ensemble."""
import argparse
import json

import lightgbm as lgb
import numpy as np

from ..dec04_readout.ridge import digest, score, zscore
from ..dec04_stack import scores
from ..dec05_history_choice.evaluate import teacher_members
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_trajectory.cache import OUT as TRAJECTORY
from ..dec05_student_views.evaluate import ANCHOR, SOURCE
from ..dec05_teacher_gate.trees import OUT as TREE, matrix
from ..fdx_pilot import blend
from .replica import OUT as SEEDS


def main(trajectory, five=False):
    source_dir = TRAJECTORY if trajectory else SEEDS
    control_dir = SEEDS
    a_dir, a_tag, a_state, b_tag = SOURCE, "early", "selected", "swa"
    if five:
        source_dir, control_dir = source_dir/"five-epochs", SEEDS/"five-epochs"
        a_dir, a_tag, a_state, b_tag = SOURCE.parent/"exam-student", "source", "source", "source"
    dest=source_dir/"on-source-tree"
    dest.mkdir(exist_ok=True,parents=True)
    ref=json.loads((TREE/"verified/receipt.json").read_text())
    spec=json.loads((source_dir/"exam-replica/source.json").read_text())
    if spec["epochs"]!=(5 if five else 2) or spec["source_train_feeds"]!=427302 or spec["source_seed"]!=17321:
        raise ValueError("Unexpected student training")
    model=lgb.Booster(model_file=str(TREE/"residual.lgb"))
    if digest(TREE/"residual.lgb")!=ref["model_sha"]:
        raise ValueError("Unexpected source tree")
    v,g,labels,t,kt,masks,_=split_data()
    u,f,y=v["user_id"].to_numpy(),v["feed_id"].to_numpy(),labels["target"].to_numpy()
    rep={"student_share":.125,"each_seed_share_within_student":.5,"treatment":"additional six inputs" if trajectory else "new initialization and order",
         "parents":{"original_student":digest(a_dir/f"{a_state}.pt"),
                    "second_student":digest(source_dir/f"exam-replica/{b_tag}.pt"),"tree":ref["model_sha"]}}
    if trajectory:
        rep["parents"]["matched_control"]=digest(control_dir/f"exam-replica/{b_tag}.pt")
    for split,tab in (("val",v),("test",t)):
        x,n,native,names,rows=matrix(split,tab,teacher_members(split))
        assert model.feature_name()==names
        np.testing.assert_array_equal(rows,np.arange(len(rows)))
        delta=zscore(native+model.predict(x,num_threads=2).astype("f4"),n)-zscore(native,n)
        del x
        original=zscore(np.load(a_dir/f"{a_tag}-{split}.npy"),n)
        second=zscore(np.load(source_dir/f"exam-replica/{b_tag}-{split}.npy"),n)
        component=zscore(.5*(original+second),n)
        previous=original
        if trajectory:
            previous=zscore(.5*(original+zscore(np.load(control_dir/f"exam-replica/{b_tag}-{split}.npy"),n)),n)
        else:
            previous=zscore(original,n)
        for mode in (("oof","temporal") if split=="val" else ("test",)):
            shared=.875*zscore(np.load(ANCHOR/f"{mode}.npy"),n)
            # Preserve the fixed arithmetic order of the already verified file.
            values={"initial":shared+.125*zscore(original,n)+.125*delta,
                    "control":shared+.125*previous+.125*delta,
                    "candidate":shared+.125*component+.125*delta}
            if five:
                values.update(first_standalone=original,second_standalone=second,pair_standalone=component)
            if split=="test":
                rep["submission"]=blend.serialize_submission(dest/"submission.parquet",values["candidate"],kt,blend.TEMPLATE)
                rep["changes"]=blend.test_changes(values["candidate"],values["control"],np.repeat(np.arange(len(n)),n),n,kt[:,1])
                break
            mask=masks["all" if mode=="oof" else "late"]
            pv={k:score(n,y,b)[mask] for k,b in values.items()}
            met={}
            for k,b in values.items():
                obs,sig=scores.official_report(labels,b,v,g,{"held":mask})
                np.testing.assert_allclose(obs["held"],pv[k].mean(),rtol=0,atol=2e-10)
                met[k]=obs["held"]
            prior_score=ref[mode]["ndcg"]
            if five:
                first=json.loads((SEEDS.parent/"dec05_student_expand/source-checkpoints/results.json").read_text())
                if first["selection"]["selected"]!=a_tag:
                    raise ValueError("Unexpected external source-epoch selection")
                prior_score=first[mode][a_tag]
            np.testing.assert_allclose(met["initial"],prior_score,rtol=0,atol=2e-10)
            if trajectory:
                prior=json.loads((control_dir/"on-source-tree/results.json").read_text())
                np.testing.assert_allclose(met["control"],prior[mode]["candidate"],rtol=0,atol=2e-10)
            met["candidate_minus_control"]=blend.pair(pv["candidate"],pv["control"],u[mask],f[mask])
            rep[mode],rep["organizer"]=met,sig
    out=dest/"results.json"
    if out.exists() and json.loads(out.read_text())!=rep:
        raise ValueError("Independent reproduction differs from the original release")
    out.write_text(json.dumps(rep,indent=2,allow_nan=False)+"\n")
    print(rep["oof"],rep["temporal"],rep["submission"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory",action="store_true")
    parser.add_argument("--five",action="store_true")
    opt=parser.parse_args()
    main(opt.trajectory,opt.five)

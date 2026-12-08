"""Rebuild the four full-panel residual trees and verify the submitted parent on all test keys."""
import json

import lightgbm as lgb
import numpy as np

from ..dec04_readout.ridge import digest,score,zscore
from ..dec04_stack import scores
from ..dec05_history_choice.evaluate import teacher_members
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_stale_category.infer import OUT as STALE
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .bag_buyers import DEST,SEEDS
from .trees import matrix,OUT


def main():
    area=DEST/"all-seeds"
    area.mkdir(exist_ok=True,parents=True)
    control=json.loads((DEST/"results.json").read_text())
    parent=json.loads((STALE/"stochastic.json").read_text())
    models=[]
    hashes={}
    for j in range(len(SEEDS)):
        file=DEST/f"all-{j}.lgb" if j else OUT/"residual.lgb"
        hashes[file.name]=digest(file)
        if hashes[file.name]!=control["counts"]["all"+str(j)]["model_sha"]:raise ValueError("Source model digest mismatch")
        models.append(lgb.Booster(model_file=str(file)))
    rep={"hashes":hashes,"training_slates":control["counts"]["all0"]["feeds"],"seeds":SEEDS,
         "scope":"common 630241-source roster, 4 models fit on the same early 42429 feeds; equal logit weights",
         "transfer":.125,"selection":"full-panel control of the buyer-bagging experiment, retained after inspecting validation"}
    v,g,labels,t,kt,masks,_=split_data()
    u,f,y=v["user_id"].to_numpy(),v["feed_id"].to_numpy(),labels["target"].to_numpy()
    for split,tab in (("val",v),("test",t)):
        x,n,native,names,rows=matrix(split,tab,teacher_members(split))
        if any(m.feature_name()!=names for m in models):raise ValueError("Mismatched deployment view")
        np.testing.assert_array_equal(rows,np.arange(len(rows)))
        parts=[m.predict(x,num_threads=2).astype("f4") for m in models]
        single=native+parts[0]
        mean=native+np.mean(parts,axis=0)
        del x,parts
        delta=.125*(zscore(mean,n)-zscore(single,n))
        for mode in (("oof","temporal") if split=="val" else ("test",)):
            inc=np.load(STALE/f"stochastic-skip-{mode}.npy")
            final=inc+delta
            write_array(area/f"{mode}.npy",final)
            if split=="test":
                tmp=area/"parent-check.parquet"
                rebuilt=blend.serialize_submission(tmp,inc,kt,blend.TEMPLATE)
                if rebuilt["sha256"]!=parent["submission"]["sha256"]:raise ValueError("Parent predictions differ")
                tmp.unlink()
                rep["parent_test_sha"]=rebuilt["sha256"]
                rep["submission"]=blend.serialize_submission(area/"submission.parquet",final,kt,blend.TEMPLATE)
                rep["test_changes"]=blend.test_changes(final,inc,np.repeat(np.arange(len(n)),n),n,kt[:,1])
                break
            mask=masks["all" if mode=="oof" else "late"]
            report,sig=scores.official_report(labels,final,v,g,{"held":mask})
            a,b=score(n,y,final)[mask],score(n,y,inc)[mask]
            np.testing.assert_allclose([a.mean(),b.mean(),report["held"]],
                [control[mode]["all_fixed"],parent["metrics"][mode]["skip"]["wave"],a.mean()],rtol=0.,atol=2e-10)
            rep[mode]={"ndcg":report["held"],"parent":float(b.mean()),"paired":blend.pair(a,b,u[mask],f[mask])}
            rep["organizer"]=sig
    result=area/"results.json"
    if result.exists() and json.loads(result.read_text())!=json.loads(json.dumps(rep)):raise ValueError("Replay differs")
    result.write_text(json.dumps(rep,indent=2,allow_nan=False)+"\n")
    print(rep["oof"],rep["temporal"],rep["submission"],flush=True)


if __name__=="__main__":main()

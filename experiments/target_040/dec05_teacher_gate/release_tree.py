"""Reproduce the bounded submission directly from its saved residual tree and four teachers."""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from ..dec04_readout.ridge import digest,zscore
from ..dec04_stack import scores
from ..dec05_history_choice.evaluate import teacher_members
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_views.evaluate import ANCHOR,SOURCE
from ..fdx_pilot import blend
from .trees import OUT,matrix


def main():
    v,g,labels,t,kt,mask,_=split_data()
    report=json.loads((OUT/"results.json").read_text())
    model=lgb.Booster(model_file=str(OUT/"residual.lgb"))
    dest=OUT/"verified"
    dest.mkdir(exist_ok=True)
    if model.current_iteration()!=96:raise ValueError("Wrong residual ranker")
    receipt={"model_sha":digest(OUT/"residual.lgb"),"source_split":report["source_split"],
             "transfer_share":report["transfer_weight"],"parents":{}}
    for split,tab in (("val",v),("test",t)):
        teachers=teacher_members(split)
        x,n,native,names,rows=matrix(split,tab,teachers)
        if model.feature_name()!=names:raise ValueError("Features differ from stored model")
        np.testing.assert_array_equal(rows,np.arange(len(rows)))
        # A reloaded LightGBM model outputs the tree increment. Restore the four-network offset.
        delta=zscore(native+model.predict(x,num_threads=2).astype("f4"),n)-zscore(native,n)
        student=zscore(zscore(np.load(SOURCE/f"early-{split}.npy"),n),n)
        for mode in (("oof","temporal") if split=="val" else ("test",)):
            inc=np.load(ANCHOR/f"{mode}.npy")
            coeff=receipt["transfer_share"]
            s=.875*zscore(inc,n)+.125*student+coeff*delta
            receipt["parents"][mode]=[digest(ANCHOR/f"{mode}.npy"),digest(SOURCE/f"early-{split}.npy"),
                                      *[digest(Path(teachers[i].filename)) for i in (0,1,2,5)]]
            if split=="test":
                verified=blend.serialize_submission(dest/"submission.parquet",s,kt,blend.TEMPLATE)
                if verified["sha256"]!=report["submission"]["sha256"]:raise ValueError("Different rebuilt submission")
                receipt["submission"]=verified
                break
            sel=mask["all" if mode=="oof" else "late"]
            obs,sig=scores.official_report(labels,s,v,g,{"held":sel})
            np.testing.assert_allclose(obs["held"],report[mode]["fixed"],rtol=0,atol=2e-10)
            receipt[mode]={"ndcg":obs["held"],"feeds":int(sel.sum())}
            receipt["organizer"]=sig
    (dest/"receipt.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
    print(receipt["oof"],receipt["temporal"],receipt["submission"],flush=True)


if __name__=="__main__":
    main()

"""Complete a fixed two-by-two comparison of the distilled student and the teacher-pool update."""
import json

import numpy as np

from ..dec04_readout.ridge import digest, score, zscore
from ..dec04_stack import scores
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .evaluate import ANCHOR, OUT as STUDENT

OFFSET = STUDENT.parent/"dec05_teacher_gate/offset-pool"
OUT = STUDENT/"with-offset"


def main():
    v,g,labels,t,keys,masks,_=split_data()
    u,f,n = [v[k].to_numpy() for k in ("user_id","feed_id","M")]
    test_sizes=t["M"].to_numpy()
    y=labels["target"].to_numpy()
    student_report=json.loads((STUDENT/"results.json").read_text())
    offset_report=json.loads((OFFSET/"results.json").read_text())
    if student_report["selection"]!="full" or digest(ANCHOR/"submission.parquet")!="9c301d9285e7af496204c60f566b377ec464c00fa400122fd94516470937c1b3":
        raise ValueError("Unexpected student or starting ensemble")
    OUT.mkdir(exist_ok=True,parents=True)
    result={"student":student_report["student_sha256"],"offset_sha256":digest(OFFSET/"submission.parquet"),
            "student_share":.125,"source_roster":630241}
    for mode in ("oof","temporal","test"):
        split="test" if mode=="test" else "val"
        size=test_sizes if split=="test" else n
        initial=zscore(np.load(ANCHOR/f"{mode}.npy"),size)
        corrected=zscore(np.load(OFFSET/f"{mode}.npy"),size)
        student=zscore(np.load(STUDENT/f"selected-{split}.npy"),size)
        values={"initial":initial,"teacher_update":corrected, "with_student":.875*initial+.125*student,
                "both":.875*corrected+.125*student}
        write_array(OUT/f"{mode}.npy",values["both"])
        if split=="test":
            result["submission"]=blend.serialize_submission(OUT/"submission.parquet",values["both"],keys,blend.TEMPLATE)
            result["changes_from_teacher_update"]=blend.test_changes(values["both"],corrected,np.repeat(np.arange(len(size)),size),size,keys[:,1])
            break
        mask=masks["all" if mode=="oof" else "late"]
        per={k:score(size,y,vv)[mask] for k,vv in values.items()}
        vals={}
        for name,vv in values.items():
            obs,sig=scores.official_report(labels,vv,v,g,{"held":mask})
            np.testing.assert_allclose(obs["held"],per[name].mean(),rtol=0,atol=2e-10)
            vals[name]=obs["held"]
        np.testing.assert_allclose([vals["with_student"],vals["teacher_update"]],
                                   [student_report[mode]["combined"],offset_report[mode]["residual"]],rtol=0,atol=2e-6)
        for ref in ("initial","teacher_update","with_student"):
            vals[f"versus_{ref}"]=blend.pair(per["both"],per[ref],u[mask],f[mask])
        result[mode]=vals
        result["organizer"]=sig
    (OUT/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result,flush=True)


if __name__=="__main__":
    main()

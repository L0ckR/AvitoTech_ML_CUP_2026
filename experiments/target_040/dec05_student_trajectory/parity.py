"""Verify the stored sequence columns and the matched initialization on real slates."""
import json

import numpy as np
import torch
from avito_ranker.data.loader import load_split
from avito_ranker.model import Ranker
from avito_ranker.model.config import RankerConfig
from avito_ranker.model.inputs import InputView

from ..dec04_bounded_features.covis_inputs import attach
from ..dec05_native_trajectory.inputs import expand
from .cache import OUT, SOURCE
from .inputs import attach_cached


def main():
    torch.set_num_threads(1)
    state=torch.load(SOURCE/"exam-student/source.pt",map_location="cpu",mmap=True,weights_only=True)
    config=RankerConfig.from_dict(state["config"])
    bare=InputView(tuple(k for k in config.view.columns if k.file.startswith("ctx_")))
    data=load_split("val",bare,"cpu",256)
    attach("val",data,bare)
    torch.manual_seed(17321)
    before=Ranker(config).eval()
    with torch.random.fork_rng(devices=[]):
        after,new_config=expand({"model":before.state_dict()},config)
    after.eval()
    ids=np.array([0,5,13,87])
    with torch.inference_mode():
        old=data.gather(ids)
        original=before(old)[old.candidate_mask]
        attach_cached("val",data)
        new=data.gather(ids)
        extended=after(new)[new.candidate_mask]
    gap=float((original-extended).abs().max())
    if data.view!=new_config.view or gap>=1e-4:
        raise ValueError(f"Native student initialization changed by {gap}")
    check={"feeds":ids.tolist(),"candidate_rows":len(original),"old_dense":config.n_dense,
           "new_dense":new_config.n_dense,"max_abs_logit_difference_at_init":gap}
    (OUT/"parity.json").write_text(json.dumps(check,indent=2)+"\n")
    print(check,flush=True)


if __name__=="__main__":
    main()
